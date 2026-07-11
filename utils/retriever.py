from typing import List
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from .vectorstore import load_faiss_index, load_chunks_for_bm25

class HybridRetriever:
    """
    A custom retriever that combines FAISS Semantic Search and BM25 Keyword Search.
    """
    def __init__(self, vector_store_dir: str = "vector_store"):
        self.vector_store = load_faiss_index(vector_store_dir)
        self.chunks = load_chunks_for_bm25(vector_store_dir)
        
        if self.chunks:
            # Tokenize documents for BM25
            tokenized_corpus = [doc.page_content.lower().split(" ") for doc in self.chunks]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            self.bm25 = None
            
    def get_relevant_documents(self, query: str, top_k: int = 20) -> List[Document]:
        """
        Retrieves top_k/2 from FAISS and top_k/2 from BM25, combining them into a unique set.
        Returns up to top_k documents for reranking.
        """
        if not self.vector_store or not self.bm25:
            return []
            
        k_semantic = top_k // 2
        k_keyword = top_k - k_semantic
        
        # 1. Semantic Search
        semantic_docs = self.vector_store.similarity_search(query, k=k_semantic)
        
        # 2. Keyword Search (BM25)
        tokenized_query = query.lower().split(" ")
        bm25_docs = self.bm25.get_top_n(tokenized_query, self.chunks, n=k_keyword)
        
        # Combine and deduplicate
        combined = []
        seen_ids = set()
        
        for doc in semantic_docs + bm25_docs:
            chunk_id = doc.metadata.get("chunk_id")
            if chunk_id not in seen_ids:
                combined.append(doc)
                seen_ids.add(chunk_id)
                
        return combined
