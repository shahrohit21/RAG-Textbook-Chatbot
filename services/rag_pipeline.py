import os
from typing import Dict, Any, AsyncGenerator
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from utils.pdf_loader import load_directory_pdfs
from utils.chunking import chunk_documents
from utils.vectorstore import build_and_save_faiss_index
from utils.retriever import HybridRetriever
from utils.reranker import rerank_documents
from utils.conversation import get_conversation_memory
from prompts.qa_prompt import get_qa_prompt

class RAGPipeline:
    def __init__(self, data_dir: str = "data", vector_store_dir: str = "vector_store"):
        self.data_dir = data_dir
        self.vector_store_dir = vector_store_dir
        
        # We will lazy load the retriever and memory
        self._retriever = None
        self._memory = get_conversation_memory()
        
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            print("WARNING: GOOGLE_API_KEY is not set.")
            self.llm = None
        else:
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                google_api_key=api_key,
                temperature=0.0,
                streaming=True
            )
            
    def get_retriever(self):
        """Lazy load retriever to ensure it picks up the latest index."""
        if self._retriever is None:
            try:
                self._retriever = HybridRetriever(self.vector_store_dir)
            except Exception as e:
                print(f"Error loading retriever: {e}")
                self._retriever = None
        return self._retriever

    def build_index(self) -> Dict[str, Any]:
        """Loads PDFs from data_dir, chunks them, and builds FAISS/BM25 index."""
        print("Loading PDFs...")
        documents = load_directory_pdfs(self.data_dir)
        if not documents:
            return {"status": "error", "message": "No PDFs found or empty PDFs."}
            
        print(f"Chunking {len(documents)} pages...")
        chunks = chunk_documents(documents)
        
        print(f"Building index for {len(chunks)} chunks...")
        build_and_save_faiss_index(chunks, self.vector_store_dir)
        
        # Reset retriever to reload index
        self._retriever = None 
        return {"status": "success", "message": f"Indexed {len(chunks)} chunks successfully."}
        
    def clear_memory(self):
        """Clears the conversation history."""
        self._memory.clear()

    async def answer_question_stream(self, question: str) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Retrieves context, reranks, and streams the answer using the LLM.
        Yields dictionaries with either 'chunk' (for streaming text) or 'sources' (for final metadata).
        """
        retriever = self.get_retriever()
        if not retriever or not retriever.vector_store:
            yield {"error": "Index not found. Please build the index first."}
            return
            
        if not self.llm:
            yield {"error": "LLM not initialized. Check API key."}
            return
            
        # 1. Retrieve & Rerank
        raw_docs = retriever.get_relevant_documents(question, top_k=20)
        reranked = rerank_documents(question, raw_docs, top_k=5)
        
        if not reranked:
            yield {"chunk": "I could not find this information in the provided textbooks."}
            return
            
        # Format context for prompt and collect sources
        context_str = ""
        sources = []
        for i, (doc, score) in enumerate(reranked):
            meta = doc.metadata
            doc_name = meta.get("document_name", "Unknown")
            page = meta.get("page_number", "Unknown")
            subject = meta.get("subject", "Unknown")
            std = meta.get("standard", "Unknown")
            
            context_str += f"[Source {i+1} | Textbook: {doc_name} | Page: {page}]\n{doc.page_content}\n\n"
            
            sources.append({
                "document_name": doc_name,
                "subject": subject,
                "standard": std,
                "page_number": page,
                "confidence": float(score),
                "snippet": doc.page_content[:200] + "..."
            })
            
        # 2. Prepare Prompt
        prompt_template = get_qa_prompt()
        chat_history = self._memory.load_memory_variables({}).get("chat_history", [])
        
        messages = prompt_template.format_messages(
            context=context_str,
            chat_history=chat_history,
            question=question
        )
        
        # 3. Stream Generation
        full_answer = ""
        try:
            async for chunk in self.llm.astream(messages):
                if chunk.content:
                    full_answer += chunk.content
                    yield {"chunk": chunk.content}
        except Exception as e:
            yield {"error": str(e)}
            return
            
        # 4. Save to Memory
        self._memory.save_context({"question": question}, {"answer": full_answer})
        
        # 5. Yield Sources at the end
        yield {"sources": sources}
