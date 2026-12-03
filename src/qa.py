"""Phase 4: a document question-answering object that returns answers WITH sources.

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

try:                                   # the file may be named Guardrails.py or guardrails.py
    from src.Guardrails import validate_query, validate_response,check_grounding
except ImportError:
    from src.guardrails import validate_query, validate_response,check_grounding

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
        self.chunks = chunk_document(pages, CHUNKERS[chunker], chunk_size, overlap,
                                  paged=path.lower().endswith(".pdf"))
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

        hits = [self._by_text[t] for t in self.retriever.retrieve(query)]
        if not hits:                                   # nothing relevant: skip the LLM call
            log_event(query, NO_CONTEXT_ANSWER, blocked=False, chunks_used=0)
            return {"answer": NO_CONTEXT_ANSWER, "sources": [], "blocked": False}

        prompt = build_cited_prompt(query, hits)                              # NEW
        start = time.time()
        for attempt in range(len(RETRY_WAITS) + 1):                           # NEW
            try:
                raw_answer = generate_answer(self.client, prompt)             # CHANGED
                break                                                         # NEW
            except Exception as e:
                error = str(e)                                                # NEW
                busy = "503" in error or ("429" in error and "PerDay" not in error)   # NEW
                if busy and attempt < len(RETRY_WAITS):                       # NEW
                    print(f"(Gemini is busy, retrying in {RETRY_WAITS[attempt]}s...)",flush=True)   # NEW
                    time.sleep(RETRY_WAITS[attempt])                          # NEW
                    continue                                                  # NEW
                message = f"The model call failed: {error}"  
                log_event(query, message, blocked=False, chunks_used=len(hits))
                return {"answer": message, "sources": [], "blocked": False}
        latency_ms = round((time.time() - start) * 1000, 1)

        answer = validate_response(raw_answer)
        warnings = check_grounding(answer, [h["text"] for h in hits])     
        log_event(query, answer, blocked=False, chunks_used=len(hits), latency_ms=latency_ms,
                  warnings=warnings)

        cited = cited_numbers(answer)
        sources = [{"n": n, "page": c["page"], "end_page": c.get("end_page"), "text": c["text"],
            "cited": n in cited}
           for n, c in enumerate(hits, start=1)]
        return {"answer": answer, "sources": sources, "blocked": False,"warnings": warnings}