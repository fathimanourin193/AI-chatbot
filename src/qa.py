"""Phase 4: a document question-answering object that returns answers WITH sources.
Summary-style questions ("what is this document about?") read the whole document (src/summary.py).

    qa = DocumentQA('data/manual.pdf', client)
    result = qa.ask('How long is the warranty?')
    result['answer']    -> text containing citations like [1]
    result['sources']   -> [{'n': 1, 'page': 12, 'text': '...', 'cited': True}, ...]
"""

import re
import time

from src.chunking import chunk_text, chunk_text_fixed, chunk_document
from src.config import CHUNK_SIZE, CHUNK_OVERLAP
from src.factory import build_retriever
from src.llm import build_cited_prompt, generate_answer
from src.loader import load_pages
from src.logger import log_event
from src.small_talk import small_talk_reply
from src import summary

try:                                   # the file may be named Guardrails.py or guardrails.py
    from src.Guardrails import validate_query, validate_response, check_grounding
except ImportError:
    from src.guardrails import validate_query, validate_response, check_grounding

CHUNKERS = {"fixed": chunk_text_fixed, "sentence": chunk_text}
NO_CONTEXT_ANSWER = "I couldn't find anything relevant in the document for that question."
RETRY_WAITS = [5, 15]   # seconds to wait before retry 1 and retry 2 (for 503 / short 429 errors)


def cited_numbers(answer: str) -> set[int]:
    """Finds citation numbers in the answer: [1], [2] and also [1, 3]."""
    numbers = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    return numbers


class DocumentQA:
    def __init__(self, path: str, client, retriever: str = "hybrid-chroma", chunker: str = "sentence",
                 chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
        self.client = client
        pages = load_pages(path)
        self.pages = pages                                   # kept for summary mode
        self.paged = path.lower().endswith(".pdf")
        self.fingerprint = summary.document_fingerprint(pages)
        # whole-document chunking (the setup that scored best), with page numbers attached
        self.chunks = chunk_document(pages, CHUNKERS[chunker], chunk_size, overlap,
                                     paged=self.paged)
        self.retriever = build_retriever(retriever, [c["text"] for c in self.chunks])
        self._by_text = {}
        for chunk in self.chunks:
            self._by_text.setdefault(chunk["text"], chunk)

    def ask(self, query: str) -> dict:
        reply = small_talk_reply(query)                  # "hi", "thanks", "okay", "bye"...
        if reply:                                         # answer directly: no search, no Gemini call
            return {"answer": reply, "sources": [], "blocked": False, "warnings": [],
                    "small_talk": True}

        ok, error_msg = validate_query(query)
        if not ok:
            log_event(query, error_msg, blocked=True)
            return {"answer": f"[Blocked by guardrail] {error_msg}", "sources": [], "blocked": True}

        if summary.is_summary_question(query):              # about the WHOLE document
            return self.summarize(query)

        hits = [self._by_text[t] for t in self.retriever.retrieve(query)]
        if not hits:                                   # nothing relevant: skip the LLM call
            log_event(query, NO_CONTEXT_ANSWER, blocked=False, chunks_used=0)
            return {"answer": NO_CONTEXT_ANSWER, "sources": [], "blocked": False}

        return self._answer(query, build_cited_prompt(query, hits), hits)

    # ---------- summary mode ----------

    def cached_summary(self, query: str):
        """A saved answer to this summary question about this document, or None."""
        if not summary.is_summary_question(query):
            return None
        return summary.load_cached(self.fingerprint, query)

    def summarize(self, query: str) -> dict:
        cached = self.cached_summary(query)
        if cached:                                       # asked before: no Gemini call
            log_event(query, cached["answer"], blocked=False, chunks_used=0)
            return {**cached, "cached": True}
        passages, complete = summary.summary_passages(self.pages, self.paged)
        if not passages:
            return {"answer": NO_CONTEXT_ANSWER, "sources": [], "blocked": False, "warnings": []}
        prompt = summary.build_summary_prompt(query, passages, complete, len(self.pages))
        result = self._answer(query, prompt, passages, excerpt=True)
        if not complete and not result.get("answer", "").startswith("The model call failed"):
            if self.paged and len(passages) < len(self.pages):
                note = f"This overview is based on {len(passages)} of {len(self.pages)} pages."
            else:
                note = "The document is very long, so this overview is based on part of its text."
            result["warnings"] = result["warnings"] + [note]
        if not result["answer"].startswith("The model call failed"):
            summary.save_cached(self.fingerprint, query, result)
        return result

    # ---------- calling Gemini (shared by normal questions and summaries) ----------

    def _answer(self, query: str, prompt: str, passages: list[dict], excerpt: bool = False) -> dict:
        start = time.time()
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                raw_answer = generate_answer(self.client, prompt)
                break
            except Exception as e:
                error = str(e)
                busy = "503" in error or ("429" in error and "PerDay" not in error)
                if busy and attempt < len(RETRY_WAITS):      # temporary: wait and try again
                    print(f"(Gemini is busy, retrying in {RETRY_WAITS[attempt]}s...)", flush=True)
                    time.sleep(RETRY_WAITS[attempt])
                    continue
                message = f"The model call failed: {error}"
                log_event(query, message, blocked=False, chunks_used=len(passages))
                return {"answer": message, "sources": [], "blocked": False}
        latency_ms = round((time.time() - start) * 1000, 1)

        answer = validate_response(raw_answer)
        warnings = check_grounding(answer, [p["text"] for p in passages])      # Phase 5
        log_event(query, answer, blocked=False, chunks_used=len(passages), latency_ms=latency_ms,
                  warnings=warnings)

        cited = cited_numbers(answer)
        sources = []
        for n, p in enumerate(passages, start=1):
            if excerpt and n not in cited:
                continue                                 # summaries: keep only the pages it used
            text = p["text"]
            if excerpt and len(text) > 400:
                text = text[:400].rsplit(" ", 1)[0] + " ..."   # a whole page is too long to show
            sources.append({"n": n, "page": p["page"], "end_page": p.get("end_page"),
                            "text": text, "cited": n in cited})
        return {"answer": answer, "sources": sources, "blocked": False, "warnings": warnings}