"""
Phase 6: the web API (backend) for DocuQA.

Start it from the project root:
    uvicorn api:app --reload

Then open http://127.0.0.1:8000/docs to try every endpoint in your browser.

Endpoints
    GET  /health       is the server running?
    POST /documents    upload a .pdf or .txt file  -> returns a document_id
    GET  /documents    list the uploaded documents
    POST /ask          {"document_id": "...", "question": "..."} -> answer + sources

The bot logic is NOT here: it is the same DocumentQA from src/qa.py that cli.py uses.
"""

import os
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from google import genai
from pydantic import BaseModel

from src.qa import DocumentQA

UPLOAD_DIR = "uploads"
ALLOWED_TYPES = {".pdf", ".txt"}
MAX_UPLOAD_MB = 10
BUSY_MESSAGE = "The AI service is busy right now. Please try again in a minute."
FAILED_MESSAGE = "Sorry, the answer could not be generated. Please try again."

app = FastAPI(title="DocuQA API", description="Ask questions about your documents (RAG).")

_client = None
documents = {}      # document_id -> {"name": ..., "qa": DocumentQA}  (kept in memory)


def get_client():
    """Create the Gemini client once, the first time it is needed."""
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=500, detail="Server error: GEMINI_API_KEY is not set.")
        _client = genai.Client(api_key=api_key)
    return _client


class Question(BaseModel):
    document_id: str
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "documents_loaded": len(documents)}


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    extension = os.path.splitext(file.filename or "")[1].lower()
    if extension not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are allowed.")
    content = await file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"File is larger than {MAX_UPLOAD_MB} MB.")
    if not content:
        raise HTTPException(status_code=400, detail="The file is empty.")

    # Save under a random name, never the user's file name (safer: no odd paths or overwrites)
    document_id = uuid.uuid4().hex[:12]
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    path = os.path.join(UPLOAD_DIR, document_id + extension)
    with open(path, "wb") as f:
        f.write(content)

    try:
        qa = DocumentQA(path, get_client())
    except HTTPException:
        raise
    except Exception as e:
        os.remove(path)
        raise HTTPException(status_code=400, detail=f"Could not read this document: {e}")
    if not qa.chunks:
        os.remove(path)
        raise HTTPException(status_code=400, detail="No text found. Is this a scanned PDF?")

    documents[document_id] = {"name": file.filename, "qa": qa}
    pages = max((c["end_page"] or c["page"] or 0) for c in qa.chunks) or None
    return {"document_id": document_id, "name": file.filename,
            "chunks": len(qa.chunks), "pages": pages}


@app.get("/documents")
def list_documents():
    return [{"document_id": d_id, "name": d["name"], "chunks": len(d["qa"].chunks)}
            for d_id, d in documents.items()]


@app.post("/ask")
def ask(body: Question):
    document = documents.get(body.document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Unknown document_id. Upload the document first.")

    result = document["qa"].ask(body.question)

    # qa.py returns the raw error text when Gemini fails; show users a short message instead
    # (the full error is already saved in logs/events.jsonl)
    if result["answer"].startswith("The model call failed"):
        busy = "503" in result["answer"] or "429" in result["answer"]
        return {"answer": BUSY_MESSAGE if busy else FAILED_MESSAGE, "sources": [],
                "blocked": False, "warnings": [], "error": True}

    result["error"] = False
    result.setdefault("warnings", [])
    return result