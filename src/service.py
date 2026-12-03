"""The DocuQA "service": upload documents and ask questions.

This is the logic that used to live inside api.py. It is now in its own file so
that TWO front doors can use it:
  - api.py  (FastAPI): the web API, for running locally or with Docker
  - app.py  (Streamlit) in "local" mode: for hosts that only run Streamlit,
            like Streamlit Community Cloud (free)
Both get exactly the same checks, daily limit and friendly error messages.
"""

import os
import uuid
from collections import OrderedDict
from datetime import date

from google import genai

from src.qa import DocumentQA
from src.small_talk import small_talk_reply

UPLOAD_DIR = "uploads"
ALLOWED_TYPES = {".pdf", ".txt"}
MAX_UPLOAD_MB = 10
MAX_DOCUMENTS = 20          # keep at most 20 documents in memory; the oldest is removed first
BUSY_MESSAGE = "The AI service is busy right now. Please try again in a minute."
FAILED_MESSAGE = "Sorry, the answer could not be generated. Please try again."
LIMIT_MESSAGE = "This demo has reached its question limit for today. Please try again tomorrow."
QUOTA_MESSAGE = "The AI service's daily limit has been reached. Please try again tomorrow."

class ServiceError(Exception):
    """An error to show the user, with an HTTP-style status code (400, 404, 500)."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


_client = None
documents = OrderedDict()                  # document_id -> {"name": ..., "qa": DocumentQA, "path": ...}
usage = {"day": None, "questions": 0}      # questions asked today (kept in memory)


def max_questions_per_day() -> int:
    """Daily question limit for the whole server (0 = no limit). Read from the
    environment each time, so it works however the app was started."""
    return int(os.environ.get("MAX_QUESTIONS_PER_DAY", "0") or 0)


def get_client():
    """Create the Gemini client once, the first time it is needed."""
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ServiceError(500, "Server error: GEMINI_API_KEY is not set.")
        _client = genai.Client(api_key=api_key)
    return _client


def daily_limit_reached() -> bool:
    """Counts this question and says whether today's limit is already used up."""
    today = date.today().isoformat()
    if usage["day"] != today:                 # a new day: start counting again
        usage["day"], usage["questions"] = today, 0
    limit = max_questions_per_day()
    if limit and usage["questions"] >= limit:
        return True
    usage["questions"] += 1
    return False


def health() -> dict:
    return {"status": "ok", "documents_loaded": len(documents),
            "questions_today": usage["questions"], "daily_limit": max_questions_per_day() or None}


def add_document(filename: str, content: bytes) -> dict:
    """Check, save and index an uploaded file. Returns its document_id and size."""
    extension = os.path.splitext(filename or "")[1].lower()
    if extension not in ALLOWED_TYPES:
        raise ServiceError(400, "Only .pdf and .txt files are allowed.")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ServiceError(400, f"File is larger than {MAX_UPLOAD_MB} MB.")
    if not content:
        raise ServiceError(400, "The file is empty.")

    # Save under a random name, never the user's file name (safer: no odd paths or overwrites)
    document_id = uuid.uuid4().hex[:12]
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    path = os.path.join(UPLOAD_DIR, document_id + extension)
    with open(path, "wb") as f:
        f.write(content)

    try:
        qa = DocumentQA(path, get_client())
    except ServiceError:
        os.remove(path)
        raise
    except Exception as e:
        os.remove(path)
        raise ServiceError(400, f"Could not read this document: {e}")
    if not qa.chunks:
        os.remove(path)
        raise ServiceError(400, "No text found. Is this a scanned PDF?")

    documents[document_id] = {"name": filename, "qa": qa, "path": path}
    while len(documents) > MAX_DOCUMENTS:              # forget the oldest document
        _, old = documents.popitem(last=False)
        if os.path.exists(old["path"]):
            os.remove(old["path"])

    pages = max((c["end_page"] or c["page"] or 0) for c in qa.chunks) or None
    return {"document_id": document_id, "name": filename, "chunks": len(qa.chunks), "pages": pages}


def list_documents() -> list:
    return [{"document_id": d_id, "name": d["name"], "chunks": len(d["qa"].chunks)}
            for d_id, d in documents.items()]


def ask(document_id: str, question: str) -> dict:
    """Answer a question about an uploaded document."""
    document = documents.get(document_id)
    if document is None:
        raise ServiceError(404, "Unknown document_id. Upload the document first.")
     # Small talk is answered without Gemini, so it does not count towards the daily limit
    if small_talk_reply(question) is None and daily_limit_reached():
        return {"answer": LIMIT_MESSAGE, "sources": [], "blocked": False, "warnings": [], "error": True}

    result = document["qa"].ask(question)

    # qa.py returns the raw error text when Gemini fails; show users a short message instead
    # (the full error is already saved in logs/events.jsonl)
    if result["answer"].startswith("The model call failed"):
        error = result["answer"]
        print(f"({error[:300]})",flush=True)                         # show the real error in the server log
        if "429" in error and "PerDay" in error:          # Gemini's free daily quota is used up
            message = QUOTA_MESSAGE
        elif "503" in error or "429" in error:            # overloaded, or too many requests this minute
            message = BUSY_MESSAGE
        else:
            message = FAILED_MESSAGE
        return {"answer": message, "sources": [], "blocked": False, "warnings": [], "error": True}

    result["error"] = False
    result.setdefault("warnings", [])
    return result