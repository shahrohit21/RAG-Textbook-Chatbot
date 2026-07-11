import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import os
from langchain_core.documents import Document
from .metadata import extract_metadata_from_filename

def extract_text_with_ocr(page: fitz.Page) -> str:
    """Extracts text from a PyMuPDF page, falling back to OCR if no text is found."""
    text = page.get_text("text").strip()
    if text:
        return text
    
    # Fallback to OCR if page is likely an image
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # Higher resolution for OCR
    img_data = pix.tobytes("png")
    image = Image.open(io.BytesIO(img_data))
    
    try:
        # Tesseract must be installed on the system
        ocr_text = pytesseract.image_to_string(image, lang='eng+guj+hin').strip()
        return ocr_text
    except Exception as e:
        print(f"OCR failed: {e}")
        return ""

def load_pdf_documents(pdf_path: str) -> list[Document]:
    """Loads a PDF and returns a list of LangChain Documents with metadata."""
    filename = os.path.basename(pdf_path)
    base_metadata = extract_metadata_from_filename(filename)
    
    documents = []
    doc = fitz.open(pdf_path)
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = extract_text_with_ocr(page)
        
        if text.strip():
            metadata = base_metadata.copy()
            metadata["page_number"] = page_num + 1  # 1-indexed
            
            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata
                )
            )
            
    doc.close()
    return documents

def load_directory_pdfs(directory: str) -> list[Document]:
    """Loads all PDFs from a directory."""
    all_documents = []
    if not os.path.exists(directory):
        return all_documents
        
    for filename in os.listdir(directory):
        if filename.lower().endswith('.pdf'):
            path = os.path.join(directory, filename)
            docs = load_pdf_documents(path)
            all_documents.extend(docs)
            
    return all_documents
