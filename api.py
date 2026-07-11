import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List
from services.rag_pipeline import RAGPipeline
import json

app = FastAPI(title="GSSTB Conversational RAG API")
pipeline = RAGPipeline()

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

class ChatRequest(BaseModel):
    question: str

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/upload")
async def upload_pdf(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
        
    saved_files = []
    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            continue
            
        file_path = os.path.join(DATA_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_files.append(file.filename)
        
    return {"status": "success", "uploaded_files": saved_files}

@app.post("/index")
def build_index():
    result = pipeline.build_index()
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("message"))
    return result

@app.delete("/index")
def delete_index():
    vector_store_dir = pipeline.vector_store_dir
    if os.path.exists(vector_store_dir):
        shutil.rmtree(vector_store_dir)
        pipeline._retriever = None
        return {"status": "success", "message": "Index deleted successfully."}
    return {"status": "success", "message": "No index to delete."}
    
@app.delete("/memory")
def clear_memory():
    pipeline.clear_memory()
    return {"status": "success", "message": "Conversation memory cleared."}

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Streaming chat endpoint.
    Yields Server-Sent Events (SSE) format or direct chunks.
    Streamlit handles formatting better, so we'll yield json strings.
    """
    async def event_generator():
        try:
            async for data in pipeline.answer_question_stream(request.question):
                yield f"data: {json.dumps(data)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            
    return StreamingResponse(event_generator(), media_type="text/event-stream")
