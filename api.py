"""
DocuQA web API (backend), built with FastAPI.

Start it from the project root:
    uvicorn api:app --reload

Then open http://127.0.0.1:8000/docs to try every endpoint in your browser.

Endpoints
    GET  /health       is the server running? (also shows today's question count)
    POST /documents    upload a .pdf or .txt file  -> returns a document_id
    GET  /documents    list the uploaded documents
    POST /ask          {"document_id": "...", "question": "..."} -> answer + sources

This file only turns web requests into calls to src/service.py, where the real work happens.
"""

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src import service

app = FastAPI(title="DocuQA API", description="Ask questions about your documents (RAG).")


class Question(BaseModel):
    document_id: str
    question: str


@app.get("/health")
def health():
    return service.health()


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    content = await file.read()
    try:
        return service.add_document(file.filename, content)
    except service.ServiceError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)


@app.get("/documents")
def list_documents():
    return service.list_documents()


@app.post("/ask")
def ask(body: Question):
    try:
        return service.ask(body.document_id, body.question)
    except service.ServiceError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)