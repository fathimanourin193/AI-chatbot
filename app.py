"""
DocuQA web page (frontend), built with Streamlit.

Two ways to run it, chosen with the DOCUQA_MODE setting:

  "api"   (default)  the page sends requests to the FastAPI backend in api.py.
                     Start the backend first, in another terminal:
                         uvicorn api:app --reload
                     then:
                         streamlit run app.py

  "local"            the page runs the bot itself (src/service.py), no backend needed.
                     Used on Streamlit Community Cloud, which can only run Streamlit.
                         $env:DOCUQA_MODE='local'; streamlit run app.py
"""

import os

import requests
import streamlit as st

# On Streamlit Community Cloud, settings are typed into its "Secrets" box.
# Copy them into environment variables, where the rest of the code looks for them.
try:
    for _key in ("GEMINI_API_KEY", "MAX_QUESTIONS_PER_DAY", "DOCUQA_MODE"):
        if _key in st.secrets and _key not in os.environ:
            os.environ[_key] = str(st.secrets[_key])
except Exception:                     # no secrets file (normal on your own computer)
    pass

API_URL = os.environ.get("DOCUQA_API_URL", "http://127.0.0.1:8000")
MODE = os.environ.get("DOCUQA_MODE", "api").strip().lower()

st.set_page_config(page_title="DocuQA", page_icon="📄")
st.title("DocuQA")
st.caption("Upload a PDF or text document and ask questions about it. Answers cite their sources.")


def page_label(source):
    page, end = source.get("page"), source.get("end_page")
    if not page:
        return "document"
    return f"pages {page}-{end}" if end and end != page else f"page {page}"


def upload_document(name: str, content: bytes):
    """Returns (info, None) on success or (None, error message)."""
    if MODE == "local":
        from src import service
        try:
            return service.add_document(name, content), None
        except service.ServiceError as e:
            return None, e.detail
    try:
        response = requests.post(f"{API_URL}/documents", files={"file": (name, content)}, timeout=300)
    except requests.ConnectionError:
        return None, f"Cannot reach the API at {API_URL}. Is `uvicorn api:app` running?"
    if response.status_code != 200:
        return None, response.json().get("detail", "Upload failed.")
    return response.json(), None


def ask_question(document_id: str, question: str) -> dict:
    """Returns the answer dictionary (answer, sources, warnings, blocked, error)."""
    if MODE == "local":
        from src import service
        try:
            return service.ask(document_id, question)
        except service.ServiceError as e:
            return {"answer": e.detail, "error": True}
    try:
        response = requests.post(f"{API_URL}/ask", timeout=120,
                                 json={"document_id": document_id, "question": question})
    except requests.ConnectionError:
        return {"answer": "Cannot reach the API. Is it still running?", "error": True}
    if response.status_code != 200:
        return {"answer": response.json().get("detail", "Request failed."), "error": True}
    return response.json()


def show_answer(result):
    if result.get("blocked"):
        st.error(result["answer"])
        return
    if result.get("error"):
        st.warning(result["answer"])
        return
    st.markdown(result["answer"])
    for warning in result.get("warnings", []):
        st.caption(f"Check: {warning}")
    sources = result.get("sources", [])
    cited = [s for s in sources if s.get("cited")]
    if cited:
        with st.expander(f"Sources ({len(cited)})"):
            for s in cited:
                st.markdown(f"**[{s['n']}] {page_label(s)}**")
                st.caption(" ".join(s["text"].split()))


# ---------- 1. Upload ----------
uploaded = st.file_uploader("Document", type=["pdf", "txt"])
if uploaded is not None and st.session_state.get("file_key") != (uploaded.name, uploaded.size):
    with st.spinner("Reading and indexing the document..."):
        info, error = upload_document(uploaded.name, uploaded.getvalue())
    if error:
        st.error(error)
        st.stop()
    st.session_state.file_key = (uploaded.name, uploaded.size)
    st.session_state.document = info
    st.session_state.messages = []

document = st.session_state.get("document")
if not document:
    st.info("Upload a document to start.")
    st.stop()

pages = f", {document['pages']} pages" if document.get("pages") else ""
st.success(f"Ready: {document['name']} ({document['chunks']} chunks{pages})")

# ---------- 2. Chat ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            show_answer(message["content"])

question = st.chat_input("Ask a question about the document")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = ask_question(document["document_id"], question)
        show_answer(result)
    st.session_state.messages.append({"role": "assistant", "content": result})