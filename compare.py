"""Print one table comparing every saved evaluation run.

Usage:  python compare.py
Copy the table into your README to show how each change affected the scores.
"""

import glob
import json


def pct(num, den):
    return f"{100 * num / den:.0f}%" if den else "-"


rows = []
for path in sorted(glob.glob("evaluation/results/*.json")):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    summary = data.get("summary", {})
    overall = summary.get("ALL", {})
    para = summary.get("paraphrase", {})
    rows.append([
        data.get("tag", "?"),
        data.get("document", "?").split("/")[-1],
        data.get("retriever", "tfidf"),  
       f"{data.get('chunker', 'fixed')}/{data.get('chunk_size', 500)}/top{data.get('top_k', 3)}" + ("+pages" if data.get("by_page") else ""),
        str(data.get("n_chunks", "?")),
        pct(overall.get("retrieval_hits", 0), overall.get("retrieval_total", 0)),
        pct(para.get("retrieval_hits", 0), para.get("retrieval_total", 0)),
        pct(overall.get("answers_correct", 0), overall.get("n", 0)) if "answers_correct" in overall else "-",
        ("answers" if "answers_correct" in overall else "retrieval") + ("" if data.get("complete", True) else " (partial)"),
    ])

header = ["tag", "document", "retriever","chunker/size/k", "chunks", "retr. hit", "paraphrase", "answers ok", "run type"]
widths = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
for r in [header] + rows:
    print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))