from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Splits documents into smaller chunks using RecursiveCharacterTextSplitter.
    Configured for 1000 characters chunk size with 200 characters overlap.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # Assign chunk IDs for tracking
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{chunk.metadata.get('document_name')}_page{chunk.metadata.get('page_number')}_chunk{i}"
        
    return chunks
