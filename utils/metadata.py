from pydantic import BaseModel, Field
from typing import Optional
import re

class DocumentMetadata(BaseModel):
    document_name: str
    subject: Optional[str] = "Unknown"
    standard: Optional[str] = "Unknown"
    page_number: int
    chunk_id: Optional[str] = None

def extract_metadata_from_filename(filename: str) -> dict:
    """
    Attempts to extract Subject and Standard from the filename.
    Expected format examples: 'Math_Std10.pdf', 'Science_Standard_9.pdf'
    """
    metadata = {
        "document_name": filename,
        "subject": "Unknown",
        "standard": "Unknown"
    }
    
    # Simple regex to find "StdX" or "Standard X"
    std_match = re.search(r'(std|standard)[\s_]*(\d+)', filename, re.IGNORECASE)
    if std_match:
        metadata["standard"] = f"Standard {std_match.group(2)}"
        
    # Attempt to extract subject (first word before any standard/number)
    # This is a very basic heuristic.
    subj_match = re.match(r'^([a-zA-Z]+)[\s_]*', filename)
    if subj_match and subj_match.group(1).lower() not in ["std", "standard"]:
        metadata["subject"] = subj_match.group(1).capitalize()
        
    return metadata
