from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from typing import List, Tuple

# Initialize CrossEncoder (this will download a pre-trained model on first run)
# 'cross-encoder/ms-marco-MiniLM-L-6-v2' is a good lightweight model for ranking
try:
    reranker_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)
except Exception as e:
    print(f"Failed to load CrossEncoder model: {e}")
    reranker_model = None

def rerank_documents(query: str, documents: List[Document], top_k: int = 5) -> List[Tuple[Document, float]]:
    """
    Reranks a list of documents using a CrossEncoder based on query relevance.
    Returns the top_k documents along with their confidence scores.
    """
    if not documents:
        return []
        
    if not reranker_model:
        # Fallback if model fails to load
        return [(doc, 0.0) for doc in documents[:top_k]]
        
    # Prepare input pairs for the CrossEncoder
    pairs = [[query, doc.page_content] for doc in documents]
    
    # Get relevance scores
    scores = reranker_model.predict(pairs)
    
    # Sort documents by score descending
    scored_docs = list(zip(documents, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    # Return top K
    return scored_docs[:top_k]
