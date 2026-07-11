# Conversational RAG Architecture

The architecture of the GSSTB Textbooks Conversational RAG system is designed for high accuracy and minimal hallucination.

## Data Pipeline

1. **Document Ingestion (`PDF`)**: Users upload PDF files via the Streamlit UI or API.
2. **Text Extraction (`Loader`)**: `PyMuPDF` extracts text. If scanned pages are detected, `pytesseract` performs OCR. Metadata (Subject, Standard, Page Number) is preserved.
3. **Segmentation (`Chunking`)**: `RecursiveCharacterTextSplitter` divides text into chunks of 1000 characters with a 200-character overlap to retain context across boundaries.
4. **Vectorization (`Embedding`)**: Chunks are processed by `GoogleGenerativeAIEmbeddings` into dense vector representations.
5. **Storage (`FAISS` & `BM25`)**: Dense vectors are stored in a FAISS index, and terms are indexed in a BM25 sparse index to support Hybrid Search.

## Query Pipeline

1. **User Input**: A user submits a query via the Streamlit chat interface. The `ConversationBufferMemory` appends context from the previous turns.
2. **Retrieval (`Retriever`)**: The Hybrid Search retrieves the top results based on semantic similarity (FAISS) and keyword matching (BM25).
3. **Refinement (`Reranker`)**: A `sentence-transformers` CrossEncoder reranks the top 20 combined results and returns the top 5 most relevant chunks.
4. **Generation (`LLM`)**: The top 5 chunks are injected into a strict system prompt (defined in `qa_prompt.py`).
5. **Response Delivery (`Answer`)**: Gemini 2.5 Flash streams the generated answer back to the UI. It includes mandatory citations (Textbook, Subject, Standard, Page, Snippet) if an answer is found, or states a standard refusal if not.
