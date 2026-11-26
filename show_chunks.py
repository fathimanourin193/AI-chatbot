"""
Show WHY a question hit or missed: which chunks were retrieved, and where the
chunk holding the right answer ranked.

Usage (use the same settings as the run you want to inspect):

  python show_chunks.py evaluation/nova_duo_questions.json e07 --retriever embeddings --chunker sentence --chunk-size 500
  python show_chunks.py evaluation/nova_duo_questions.json e07 --retriever tfidf --chunker sentence --chunk-size 500
"""

import argparse
import json

from src.loader import load_document
from src.chunking import chunk_text, chunk_text_fixed
from src.factory import build_retriever
from src.config import TOP_K, CHUNK_SIZE, CHUNK_OVERLAP

CHUNKERS = {"fixed": chunk_text_fixed, "sentence": chunk_text}


def norm(text: str) -> str:
    return " ".join(text.lower().replace("\u2019", "'").split())


def short(text: str, n: int = 350) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " ..."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("questions")
    p.add_argument("question_id", help="for example e07")
    p.add_argument("--retriever", choices=["tfidf", "embeddings", "hybrid"], default="tfidf")
    p.add_argument("--chunker", choices=list(CHUNKERS), default="fixed")
    p.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    p.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    args = p.parse_args()

    spec = json.load(open(args.questions, encoding="utf-8"))
    q = next((x for x in spec["questions"] if x["id"] == args.question_id), None)
    if q is None:
        raise SystemExit(f"No question with id {args.question_id}")

    chunks = CHUNKERS[args.chunker](load_document(spec["document"]), args.chunk_size, args.overlap)
    retriever = build_retriever(args.retriever, chunks)

    print(f"Question : {q['question']}")
    print(f"Snippet  : {q.get('source_snippet')}")
    print(f"Settings : retriever={args.retriever} chunker={args.chunker} size={args.chunk_size} -> {len(chunks)} chunks\n")

    # Full ranking of all chunks, best first (TF-IDF leaves out chunks with no shared words)
    ranking = retriever.retrieve(q["question"], len(chunks))
    snippet = norm(q["source_snippet"]) if q.get("source_snippet") else None
    holders = [i for i, c in enumerate(chunks) if snippet and snippet in norm(c)]

    if snippet:
        print("Chunk(s) that contain the answer:", holders or "NONE (the snippet is split across chunks)")
        for i in holders:
            rank = next((r + 1 for r, c in enumerate(ranking) if c == chunks[i]), None)
            where = f"rank {rank} of {len(ranking)}" if rank else "not returned at all (no shared words)"
            print(f"  chunk {i}: {where}  (the bot only uses the top {TOP_K})")
            print(f"    {short(chunks[i])}\n")

    print(f"What the bot actually retrieved (top {TOP_K}):")
    for r, c in enumerate(ranking[:TOP_K], start=1):
        mark = "  <-- has the answer" if snippet and snippet in norm(c) else ""
        print(f"  #{r}{mark}\n    {short(c)}\n")
    if not ranking:
        print("  (nothing retrieved)")


if __name__ == "__main__":
    main()