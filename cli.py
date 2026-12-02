"""Terminal entry point.

  python cli.py data/nova_duo_manual.pdf
  python cli.py data/nova_duo_manual.pdf --retriever tfidf     (default is hybrid)
"""

import argparse
import os
import sys

from google import genai
from src.config import CHUNK_SIZE, CHUNK_OVERLAP
from src.qa import DocumentQA, CHUNKERS
from src.llm import page_label

def show_sources(sources: list[dict]):
    if not sources:
        return
    cited = [s for s in sources if s["cited"]]
    shown = cited or sources
    print("Sources" + (":" if cited else " (retrieved, none cited):"))
    for s in shown:
        where = page_label(s["page"], s.get("end_page"))
        snippet = " ".join(s["text"].split())[:100]
        print(f"  [{s['n']}] {where}: {snippet}...")


def main():
    parser = argparse.ArgumentParser(description="Ask questions about a document.")
    parser.add_argument("document", help="path to a .pdf or .txt file")
    parser.add_argument("--retriever", choices=["tfidf", "embeddings", "hybrid","chroma","hybrid-chroma"], default="hybrid-chroma")
    parser.add_argument("--chunker", choices=list(CHUNKERS), default="sentence")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: Set your GEMINI_API_KEY environment variable first.")
        print("  Windows (PowerShell): $env:GEMINI_API_KEY='your_key_here'")
        print("  Mac/Linux:            export GEMINI_API_KEY='your_key_here'")
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    print(f"Loading document: {args.document}")
    qa = DocumentQA(args.document, client, args.retriever, args.chunker, args.chunk_size, args.overlap)
    print(f"Document split into {len(qa.chunks)} chunks (retriever: {args.retriever}).")
    print("\nRAG bot ready. Type your questions (or 'exit' to quit).\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in ("exit", "quit"):
            break
        result = qa.ask(query)
        print(f"\nBot: {result['answer']}\n")
        for warning in result.get("warnings", []):          # Phase 5
            print(f"Check: {warning}")
        show_sources(result["sources"])
        print()


if __name__ == "__main__":
    main()