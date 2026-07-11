# Conversational RAG System for GSSTB Textbooks

A production-quality Conversational Retrieval-Augmented Generation (RAG) application designed specifically to answer questions from Gujarat State School Textbook Board (GSSTB) PDFs. 

## Project Overview

This application ingests GSSTB textbooks, processes them into searchable vectors using Google Gemini Embeddings, and provides a conversational interface powered by Gemini 2.5 Flash. It strictly adheres to answering only from the provided context and prevents hallucination.

### Key Features
- **PDF Ingestion & OCR**: Extracts text from PDFs (with Tesseract OCR support for images).
- **Hybrid Search**: Combines FAISS Semantic Search and BM25 Keyword Search for optimal retrieval.
- **Reranking**: Uses `sentence-transformers` CrossEncoder to ensure the most relevant chunks are sent to the LLM.
- **Conversational Memory**: Remembers past interactions for follow-up questions.
- **Strict Citations**: Always provides the textbook name, subject, standard, page number, and relevant text snippet.

## Architecture

![Architecture](architecture.png)

The application follows this pipeline:
1. **PDF** → Uploaded via Streamlit UI to FastAPI backend.
2. **Loader** → `PyMuPDF` and `pytesseract` extract text and metadata.
3. **Chunking** → `RecursiveCharacterTextSplitter` splits text into manageable pieces (size 1000, overlap 200).
4. **Embedding** → `GoogleGenerativeAIEmbeddings` convert chunks to vector representations.
5. **FAISS & BM25** → Store embeddings and keywords for hybrid search.
6. **Retriever** → Retrieves top results using both vector similarity and keyword matching.
7. **Reranker** → CrossEncoder reranks top 20 results and selects the best 5.
8. **LLM** → Gemini 2.5 Flash synthesizes the answer using a strict system prompt.
9. **Answer** → Streamed back to the Streamlit UI with citations.

## Folder Structure

```
rag-textbook-chatbot/
├── app.py                   # Streamlit UI
├── api.py                   # FastAPI backend
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── .env.example             # Example environment variables
├── Dockerfile               # Docker configuration
├── docker-compose.yml       # Docker Compose configuration
├── start.sh                 # Startup script for Docker
├── data/                    # Directory for uploaded PDFs
├── vector_store/            # Persisted FAISS index
├── screenshots/             # Application screenshots
├── architecture/            # Architecture diagrams
├── utils/                   # Core modules for RAG pipeline
│   ├── pdf_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vectorstore.py
│   ├── retriever.py
│   ├── reranker.py
│   ├── metadata.py
│   └── conversation.py
├── prompts/
│   └── qa_prompt.py         # System prompts
├── services/
│   └── rag_pipeline.py      # Main RAG orchestrator
└── tests/                   # Automated tests
```

## Installation and Run Instructions

### Prerequisites
- Python 3.12+
- Tesseract OCR (if running locally without Docker)
- Google Gemini API Key

### Environment Variables
Copy the `.env.example` file to `.env` and configure your API key:
```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY
```

### Option 1: Docker (Recommended)
```bash
docker-compose up --build
```
This will start both the FastAPI backend (port 8000) and the Streamlit UI (port 8501). Access the UI at `http://localhost:8501`.

### Option 2: Run Locally
1. Create a virtual environment: `python -m venv venv`
2. Activate it: `source venv/bin/activate` (or `venv\Scripts\activate` on Windows)
3. Install dependencies: `pip install -r requirements.txt`
4. Start the FastAPI backend: `uvicorn api:app --reload --port 8000`
5. In a new terminal, start the UI: `streamlit run app.py`

## API Documentation
The FastAPI backend provides standard REST endpoints. Visit `http://localhost:8000/docs` to see the interactive Swagger UI.

- `POST /upload`: Upload PDF documents.
- `POST /index`: Build the vector index.
- `POST /chat`: Send a message and get a RAG response.
- `DELETE /index`: Clear the current index.
- `GET /health`: Check API status.

## Future Improvements
- Expand OCR support for more regional languages.
- Introduce user authentication and individual profiles.
- Support more document formats (e.g., DOCX, PPTX).
- Cloud deployment configurations (AWS/GCP/Azure).
