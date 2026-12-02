"""
Evaluation runner for the RAG bot.

Usage (from the project root, with .venv activated):

  # Retrieval only: free, instant, needs no API key
  python run_eval.py evaluation/sample_doc_questions.json --tag v1-fixed500

  # Search by meaning / both (needs: python -m pip install sentence-transformers)
  python run_eval.py evaluation/sample_doc_questions.json --retriever embeddings --chunker sentence --tag emb-sent500
  python run_eval.py evaluation/sample_doc_questions.json --retriever hybrid --chunker sentence --tag hybrid-sent500

  # Retrieval + answers: calls Gemini once per question
  python run_eval.py evaluation/sample_doc_questions.json --answers --tag sent500

  # The API returned 429 / 503 errors halfway? Run the SAME command again with --resume.
  # Questions that already have a good answer are kept; only failed ones are asked again.
  python run_eval.py evaluation/sample_doc_questions.json --answers --tag sent500 --resume

Metrics:
  retrieval hit : did any of the TOP_K retrieved chunks contain the text
                  from "source_snippet"?
  answer correct: does the answer contain every word/phrase in "answer_keywords"
                  (or, for unanswerable questions, does it say it doesn't know)?
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

from src.loader import load_document, load_pages
from src.chunking import chunk_text, chunk_text_fixed, chunk_pages
from src.factory import build_retriever
from src.llm import build_prompt, generate_answer
from src.config import TOP_K, CHUNK_SIZE, CHUNK_OVERLAP

CHUNKERS = {"fixed": chunk_text_fixed, "sentence": chunk_text}
RETRIEVERS = ["tfidf", "embeddings", "hybrid","chroma", "hybrid-chroma"]

REFUSAL_MARKERS = [
    "don't have enough information",
    "do not have enough information",
    "couldn't find anything relevant",
]


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace so line breaks don't break matching."""
    return " ".join(text.lower().replace("\u2019", "'").split())


def retrieval_hit(chunks: list[str], snippet: str) -> bool:
    s = normalize(snippet)
    return any(s in normalize(c) for c in chunks)


def answer_correct(answer: str, q: dict) -> bool:
    a = normalize(answer)
    if q.get("expect_refusal"):
        return any(marker in a for marker in REFUSAL_MARKERS)
    return all(normalize(k) in a for k in q.get("answer_keywords", []))


def ask_with_retries(client, prompt: str, retries: int, wait: float) -> str:
    """Call Gemini. On an API error (429 too many requests, 503 overloaded ...)
    wait and try again, waiting a little longer each time. Returns the answer,
    or a string starting with ERROR if every attempt failed.

    If the error says the DAILY quota is used up, retrying is pointless, so
    it gives up at once with an ERROR: DAILY_QUOTA message."""
    for attempt in range(retries + 1):
        try:
            return generate_answer(client, prompt) or ""
        except Exception as e:
            msg = str(e)
            if "PerDay" in msg:
                return f"ERROR: DAILY_QUOTA: {msg}"
            if attempt == retries:
                return f"ERROR: {msg}"
            pause = wait * (attempt + 1)
            print(f"    API error ({msg[:90]}). Retrying in {pause:.0f}s...")
            time.sleep(pause)


def pct(num: int, den: int) -> str:
    return f"{100 * num / den:5.1f}%" if den else "   n/a"


def summarize(results: list[dict], use_answers: bool, quiet: bool = False) -> dict:
    groups = defaultdict(list)
    for r in results:
        groups[r["category"]].append(r)
    groups["ALL"] = results

    summary = {}
    if not quiet:
        print(f"\n{'category':<14}{'n':>4}{'retrieval hit':>16}", end="")
        print(f"{'answer correct':>18}" if use_answers else "")
    for cat, rows in groups.items():
        with_snip = [r for r in rows if "retrieval_hit" in r]
        hits = sum(r["retrieval_hit"] for r in with_snip)
        entry = {"n": len(rows), "retrieval_hits": hits, "retrieval_total": len(with_snip)}
        line = f"{cat:<14}{len(rows):>4}{pct(hits, len(with_snip)):>16}"
        if use_answers:
            correct = sum(r["answer_correct"] for r in rows)
            entry["answers_correct"] = correct
            line += f"{pct(correct, len(rows)):>18}"
        summary[cat] = entry
        if not quiet:
            print(line)
    return summary


def count_errors(results: list[dict]) -> int:
    return sum(1 for r in results if r.get("answer", "").startswith("ERROR"))


def write_results(out_path, args, doc_path, chunks, results, complete):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "tag": args.tag,
            "document": doc_path,
            "retriever": args.retriever,
            "chunker": args.chunker,
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
             "by_page": args.by_page,
            "top_k": TOP_K,
            "n_chunks": len(chunks),
            "complete": complete,
            "answer_errors": count_errors(results),
            "summary": summarize(results, args.answers, quiet=True),
            "results": results,
        }, f, indent=2, ensure_ascii=False)


def load_previous(out_path, args, n_chunks) -> dict:
    """For --resume: return the good answers saved by an earlier, interrupted run."""
    if not (args.resume and os.path.exists(out_path)):
        return {}
    with open(out_path, encoding="utf-8") as f:
        data = json.load(f)
    same = (data.get("retriever", "tfidf") == args.retriever
            and data.get("chunker", "fixed") == args.chunker
            and data.get("chunk_size") == args.chunk_size
            and data.get("overlap") == args.overlap
            and data.get("n_chunks") == n_chunks)
    if not same:
        print("--resume: the saved file used different settings, so starting from scratch.")
        return {}
    kept = {r["id"]: r for r in data["results"]
            if "answer" in r and not r["answer"].startswith("ERROR")}
    print(f"--resume: keeping {len(kept)} answers that were already saved.")
    return kept


def run(args):
    with open(args.questions, encoding="utf-8") as f:
        spec = json.load(f)

    doc_path = spec["document"]
    chunker = CHUNKERS[args.chunker]
    if args.by_page:
     chunks = [c['text'] for c in chunk_pages(load_pages(doc_path), chunker, args.chunk_size, args.overlap)]
    else:
     chunks = chunker(load_document(doc_path), args.chunk_size, args.overlap)
    retriever = build_retriever(args.retriever, chunks)
    print(f"Document: {doc_path} | retriever={args.retriever} chunker={args.chunker} size={args.chunk_size} "
          f"overlap={args.overlap} -> {len(chunks)} chunks | TOP_K={TOP_K} | "
          f"{len(spec['questions'])} questions")

    stem = os.path.splitext(os.path.basename(args.questions))[0]
    suffix = "answers" if args.answers else "retrieval"
    out_path = f"evaluation/results/{args.tag}_{stem}_{suffix}.json"
    previous = load_previous(out_path, args, len(chunks)) if args.answers else {}

    client = None
    if args.answers:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("ERROR: set GEMINI_API_KEY to use --answers.")
            sys.exit(1)
        from google import genai
        client = genai.Client(api_key=api_key)

    results = []
    stopped = False
    for q in spec["questions"]:
        if q["id"] in previous:                      # --resume: already answered well
            results.append(previous[q["id"]])
            print(f"  [{q['id']}] kept       {q['question']}")
            continue

        retrieved = retriever.retrieve(q["question"], TOP_K)
        row = {
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "n_chunks": len(retrieved),
        }
        if q.get("source_snippet"):
            row["retrieval_hit"] = retrieval_hit(retrieved, q["source_snippet"])

        if args.answers:
            if not retrieved:
                # same behaviour as the real bot: no chunks -> no LLM call
                answer = "I couldn't find anything relevant in the document for that question."
            else:
                answer = ask_with_retries(client, build_prompt(q["question"], retrieved),
                                          args.retries, args.retry_wait)
                time.sleep(args.delay)  # stay under free-tier rate limits
            row["answer"] = answer
            row["answer_correct"] = (not answer.startswith("ERROR")) and answer_correct(answer, q)

        status = ""
        if "retrieval_hit" in row:
            status += "hit " if row["retrieval_hit"] else "MISS"
        if args.answers:
            if row["answer"].startswith("ERROR"):
                status += " ERR"
            else:
                status += " ok " if row["answer_correct"] else " BAD"
        print(f"  [{q['id']}] {status:<10} {q['question']}")
        results.append(row)

        if args.answers:                              # save progress after every question
            write_results(out_path, args, doc_path, chunks, results, complete=False)
            if row["answer"].startswith("ERROR: DAILY_QUOTA"):
                stopped = True
                print("\nSTOPPED: the daily API quota is used up. Progress is saved.")
                print("Run the same command again later with --resume to finish.")
                break

    summary = summarize(results, args.answers)
    n_errors = count_errors(results)
    if n_errors:
        first = next(r["answer"] for r in results if r.get("answer", "").startswith("ERROR"))
        print(f"\nWARNING: {n_errors} of {len(results)} answers failed with an API error, so the")
        print("'answer correct' scores above are NOT reliable. First error:")
        print("  " + first[:400])
        print("Run the same command again with --resume to retry only the failed questions.")
    if stopped:
        print(f"\nNOTE: only {len(results)} of {len(spec['questions'])} questions were run.")

    write_results(out_path, args, doc_path, chunks, results, complete=not stopped)
    print(f"\nSaved details to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the RAG bot.")
    parser.add_argument("questions", help="path to a questions JSON file")
    parser.add_argument("--answers", action="store_true", help="also generate and score answers (calls Gemini)")
    parser.add_argument("--resume", action="store_true",
                        help="with --answers: keep good answers from an earlier run with the same tag and settings, retry the rest")
    parser.add_argument("--tag", default="run", help="label for this run, e.g. sent500")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="tfidf",
                        help="tfidf = keyword search (v1), embeddings = search by meaning, hybrid = both combined")
    parser.add_argument("--chunker", choices=list(CHUNKERS), default="fixed",
                        help="fixed = original v1 chunking, sentence = new chunking")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="characters per chunk")
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP, help="overlap between chunks")
    parser.add_argument("--by-page", action="store_true", help="chunk each PDF page separately ...")
    parser.add_argument("--retries", type=int, default=3, help="retries per question when the API returns an error")
    parser.add_argument("--retry-wait", type=float, default=20.0, help="base seconds to wait before a retry (grows each time)")
    parser.add_argument("--delay", type=float, default=5.0, help="seconds to wait between API calls")
    run(parser.parse_args())