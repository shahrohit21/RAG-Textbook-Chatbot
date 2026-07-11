import os
import pickle
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from .embeddings import get_embeddings_model

# Using a standard path for saving the vector store
VECTOR_STORE_DIR = "vector_store"
INDEX_NAME = "faiss_index"

def build_and_save_faiss_index(chunks: list[Document], save_dir: str = VECTOR_STORE_DIR) -> FAISS:
    """
    Builds a FAISS index from documents and saves it locally.
    Also saves the chunks for BM25 hybrid search later.
    """
    os.makedirs(save_dir, exist_ok=True)
    embeddings = get_embeddings_model()
    
    # Generate FAISS vector store (batch embedding is handled internally by LangChain integration)
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(save_dir, index_name=INDEX_NAME)
    
    # Save the raw chunks list for BM25 to use
    with open(os.path.join(save_dir, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)
        
    return vector_store

def load_faiss_index(save_dir: str = VECTOR_STORE_DIR) -> FAISS:
    """
    Loads a persisted FAISS index.
    Returns None if it doesn't exist.
    """
    if not os.path.exists(os.path.join(save_dir, f"{INDEX_NAME}.faiss")):
        return None
        
    embeddings = get_embeddings_model()
    vector_store = FAISS.load_local(save_dir, embeddings, index_name=INDEX_NAME, allow_dangerous_deserialization=True)
    return vector_store

def load_chunks_for_bm25(save_dir: str = VECTOR_STORE_DIR) -> list[Document]:
    """
    Loads the saved chunks used for building the BM25 search index.
    """
    chunks_path = os.path.join(save_dir, "chunks.pkl")
    if not os.path.exists(chunks_path):
        return []
    with open(chunks_path, "rb") as f:
        return pickle.load(f)
