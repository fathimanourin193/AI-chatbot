"""
Phase 6: the web page (frontend) for DocuQA, built with Streamlit.

It talks to the API in api.py, so start that first (in another terminal):
    uvicorn api:app --reload
Then start this page:
    streamlit run app.py
"""

import os

import requests
import streamlit as st

API_URL = os.environ.get("DOCUQA_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="DocuQA", page_icon="📄")
st.title("DocuQA")
st.caption("Upload a PDF or text document and ask questions about it. Answers cite their sources.")


def page_label(source):
    page, end = source.get("page"), source.get("end_page")
    if not page:
        return "document"
    return f"pages {page}-{end}" if end and end != page else f"page {page}"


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
        try:
            response = requests.post(f"{API_URL}/documents",
                                     files={"file": (uploaded.name, uploaded.getvalue())}, timeout=300)
        except requests.ConnectionError:
            st.error(f"Cannot reach the API at {API_URL}. Is `uvicorn api:app` running?")
            st.stop()
    if response.status_code != 200:
        st.error(response.json().get("detail", "Upload failed."))
        st.stop()
    info = response.json()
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
            try:
                response = requests.post(f"{API_URL}/ask", timeout=120,
                                         json={"document_id": document["document_id"], "question": question})
                result = response.json() if response.status_code == 200 else \
                    {"answer": response.json().get("detail", "Request failed."), "error": True}
            except requests.ConnectionError:
                result = {"answer": "Cannot reach the API. Is it still running?", "error": True}
        show_answer(result)
    st.session_state.messages.append({"role": "assistant", "content": result})