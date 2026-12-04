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
import uuid
import requests
import streamlit as st
from src import service

st.set_page_config(page_title="DocuQA", page_icon="📄", layout="centered",
                   initial_sidebar_state="expanded")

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


EXAMPLE_QUESTIONS = [
    "What is this document about?",
    "What are the most important points?",
    "Are there any warnings or limits I should know about?",
]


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

def restore_document(document_id: str):
    """Rebuild a document the app forgot when it restarted (local mode only)."""
    if MODE != "local":
        return None
    from src import service
    try:
        return service.restore_document(document_id)
    except Exception:
        return None


@st.cache_resource
def server_start_id() -> str:
    """A new id each time the app (re)starts. Used to reset the upload box after a restart,
    so it never shows a file the server no longer has."""
    return uuid.uuid4().hex[:8]

# ---------- showing answers ----------
def page_label(source):
    page, end = source.get("page"), source.get("end_page")
    if not page:
        return "Document"
    return f"Pages {page}–{end}" if end and end != page else f"Page {page}"

def show_answer(result):
    if result.get("blocked"):
        st.error(result["answer"], icon="🛡️")
        return
    if result.get("error"):
        st.warning(result["answer"], icon="⏳")
        return
    st.markdown(result["answer"])
    for warning in result.get("warnings", []):
        st.caption(f"⚠️ Check: {warning}")  
    cited = [s for s in result.get("sources", []) if s.get("cited")]  
    if cited:
        label = "1 source" if len(cited) == 1 else f"{len(cited)} sources"  
        with st.expander(f"📑 {label}"): 
            for s in cited:
                
                with st.container(border=True):  
                    st.markdown(f"**[{s['n']}]** · {page_label(s)}")  
                    st.caption(" ".join(s["text"].split())) 

def reupload_and_ask(question: str) -> dict:
    """The server forgets uploaded documents when the app restarts (for example after an
    update). If the file is still in the upload box, read it again quietly and answer the
    question, so the user never has to upload it again."""
    if uploaded is None:
        return {"answer": "The app was restarted. Please upload your document again.", "error": True}
    with st.spinner("Searching the document..."):    # same spinner as a normal question: no extra message
        info, error = upload_document(uploaded.name, uploaded.getvalue())
        if error:
            return {"answer": error, "error": True}
        st.session_state.document = info
        return ask_question(info["document_id"], question)


def answer_question(question: str):
    """Show the question, get the answer, show it, and keep both in the chat history."""
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="📄"):
        with st.spinner("Searching the document..."):
            result = ask_question(st.session_state.document["document_id"], question)
        if result.get("error") and "Unknown document_id" in result.get("answer", ""):
            result = reupload_and_ask(question)          # the app restarted and forgot the document
        show_answer(result)
    st.session_state.messages.append({"role": "assistant", "content": result})



# ---------- sidebar: upload and document info ----------

with st.sidebar:
    st.title("📄 DocuQA")
    st.caption("Ask questions about your own documents. Every answer shows where it came from.")

    uploaded = st.file_uploader("Your document", type=["pdf", "txt"], key=f"upload-{server_start_id()}",
            help="PDF or TXT with selectable text, up to 10 MB.")
        
    if uploaded is not None and st.session_state.get("file_key") != (uploaded.name, uploaded.size):
        with st.spinner("Reading and indexing..."):
            info, error = upload_document(uploaded.name, uploaded.getvalue())
        if error:
            st.error(error)
        else:
            st.session_state.file_key = (uploaded.name, uploaded.size)
            st.session_state.document = info
            st.session_state.messages = []
            st.query_params["doc"] = info["document_id"]   # remember it in the page address
    # The app restarted (or the page was refreshed): bring the document back by itself
    if not st.session_state.get("document") and st.query_params.get("doc"):
        with st.spinner("Loading your document..."):
            restored = restore_document(st.query_params["doc"])
        if restored:
            st.session_state.document = restored
            st.session_state.messages = []
        else:
            del st.query_params["doc"]  

    document = st.session_state.get("document")
    if document:
        with st.container(border=True):
            st.markdown(f"**{document['name']}**")
            pages = f" · {document['pages']} pages" if document.get("pages") else ""
            st.caption(f"✅ Ready · {document['chunks']} sections{pages}")
        if st.button("🗑️ Clear chat", use_container_width=True,
                     disabled=not st.session_state.get("messages")):
            st.session_state.messages = []
            st.rerun()

    with st.expander("How it works"):
        st.markdown(
            "1. Your document is split into small sections.\n"
            "2. For each question, the most relevant sections are found using "
            "keyword search and meaning search together.\n"
            "3. The AI answers only from those sections and cites them.\n"
            "4. If the answer isn't in the document, it says so."
        )
    st.caption("Built with Python, Gemini, sentence-transformers, Chroma and Streamlit.")

# ---------- main area ----------

if not document:
    st.title("Chat with your documents")
    st.markdown("Upload a **PDF** or **text** file in the sidebar, then ask questions in plain language.")
    st.stop()

st.session_state.setdefault("messages", [])

for message in st.session_state.messages:
    if message["role"] == "user":
        with st.chat_message("user", avatar="🧑"):
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant", avatar="📄"):
            show_answer(message["content"])

# Example questions, shown only before the first question
clicked = None
examples_box = st.empty()
if not st.session_state.messages:
    with examples_box.container():
        st.markdown("#### Ask anything about your document")
        st.caption("Try one of these, or type your own question below.")
        for i, example in enumerate(EXAMPLE_QUESTIONS):
            if st.button(example, key=f"example-{i}", use_container_width=True):
                clicked = example

typed = st.chat_input("Ask a question about the document")
question = typed or clicked
if question:
    examples_box.empty()              # hide the examples once a question is asked
    answer_question(question)
    st.rerun()                        # redraw, so the sidebar sees the new message (e.g. enables "Clear chat")

