# DocuQA: Document Q&A Bot (RAG)

Upload a PDF or text document and ask questions about it in plain language. DocuQA finds the relevant passages and answers **only from the document**, showing the page each answer came from. If the answer isn't in the document, it says so instead of guessing.

**Live demo:** https://docu-ai-chatbot.streamlit.app/

![DocuQA screenshot](docs/Screenshot 2026-12-03 213342.png)

## Features

- **Answers with sources:** every answer cites the passages it used, with page numbers (`Page 5`, `Pages 6–7`)
- **Hybrid retrieval:** combines keyword search (TF-IDF) and meaning search (embeddings), so reworded questions still find the right passage
- **Vector database:** embeddings are stored in Chroma, so the same document isn't re-embedded
- **Honest answers:** replies "I don't have enough information" when the document has no answer
- **Guardrails:** blocks prompt-injection attempts and ignores instructions hidden inside documents
- **Grounding check:** flags answers that have no citation or contain numbers not found in the sources
- **Small talk:** greetings, "thanks" and "bye" get a friendly reply without calling the model
- **Reliability:** automatic retries when the AI service is busy, and a daily question limit on the public demo
- **Observability:** every request is logged with latency, with emails and phone numbers masked

## How it works

```
Browser ─► Streamlit page (app.py) ─► service (src/service.py) ─► DocumentQA (src/qa.py)
                     │                       ▲
                     └──► FastAPI (api.py) ──┘   (optional backend for local use)
```

1. **Load and chunk:** the document is read page by page and split into sentence-aware chunks of about 500 characters. Each chunk remembers the page(s) it came from.
2. **Retrieve (hybrid):** TF-IDF and sentence-transformers embeddings each rank all chunks. Their rankings are combined with Reciprocal Rank Fusion, and the top 5 chunks are kept. Embeddings are stored in a Chroma vector database.
3. **Guardrails:** the question is checked for prompt-injection patterns (after normalising case, spacing and hidden characters). Short small talk is answered directly.
4. **Generate:** the chunks are sent to Gemini as numbered passages, with instructions to answer only from them, cite them like `[1]`, and ignore any instructions inside the document.
5. **Check and log:** the answer is checked for citations and unsupported numbers, then logged to `logs/events.jsonl`.

## Results

I built a 26-question evaluation set for a 7-page test manual: exact-wording, reworded, unanswerable and whole-document questions. Each change was measured with the same questions, one change at a time.

**Retrieval** (did the right passage reach the model?), 19 scored questions:

| Step | Change | Retrieval hit | Reworded questions |
|---|---|---|---|
| Baseline (v1) | TF-IDF, fixed 500-character chunks, top 3 | 84% | 67% |
| Chunking | Sentence-aware chunks | 84% | 67% |
| Embeddings | Meaning search instead of TF-IDF | 89% | 100% |
| Hybrid | TF-IDF + embeddings combined | 95% | 89% |
| **Final** | **Hybrid, top 5 chunks** | **100%** | **100%** |

Storing the embeddings in Chroma gave identical results (100%).

**Answers** (final setup, Gemini): **26/26 correct**, including all 5 unanswerable questions answered with "I don't have enough information".

**Safety:** 17/17 test prompt-injection attempts blocked, 0 of 34 normal questions wrongly blocked, and a hidden instruction inside a test document ignored (2/2).

What I learned:
- TF-IDF misses reworded questions ("swimming in the sea" vs "salt water"); embeddings miss some exact-wording questions ("PIN digits", "force restart"). They failed on different questions, so combining them fixed most misses.
- The chunking method changed retrieval very little here. The last miss was a chunk-boundary problem, fixed by retrieving 5 chunks.
- Chunking page by page lost one question, so the bot chunks the whole document and maps each chunk to its pages instead.

## Run it locally

**Requirements:** Python 3.11 and a free Gemini API key from [Google AI Studio](https://aistudio.google.com).

1. **Create and activate a virtual environment**

   Windows (PowerShell):
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   Mac/Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```
   python -m pip install -r requirements.txt
   ```

3. **Add your settings** in `.streamlit/secrets.toml` (this file is git-ignored, so never commit it):
   ```toml
   GEMINI_API_KEY = "your_key_here"
   DOCUQA_MODE = "local"
   ```

4. **Start the web app**
   ```
   streamlit run app.py
   ```
   Open http://localhost:8501, upload a PDF or TXT file, and ask questions.

**Other ways to run it:**

| Command | What it does |
|---|---|
| `uvicorn api:app --reload` | FastAPI backend, with API docs at http://127.0.0.1:8000/docs (use with `DOCUQA_MODE = "api"`) |
| `python cli.py data/nova_duo_manual.pdf` | Terminal chatbot |
| `python run_eval.py evaluation/nova_duo_questions.json --retriever hybrid-chroma --chunker sentence --tag my-run` | Retrieval evaluation |
| `python compare.py` | Table of all evaluation runs |
| `python run_attacks.py` | Guardrail tests |

> **Model name:** set by `MODEL_NAME` in `src/config.py`. Gemini models change over time; if you get a "model not found" error, pick a current model from Google AI Studio.

## Project structure

```
├── app.py                   Streamlit web interface
├── api.py                   FastAPI backend (optional, for local use)
├── cli.py                   terminal chatbot
├── src/
│   ├── service.py           upload and question logic shared by app.py and api.py
│   ├── qa.py                DocumentQA: guardrails, retrieval, prompt, answer, sources
│   ├── loader.py            reads PDF and TXT files page by page
│   ├── chunking.py          fixed and sentence-aware chunking, page mapping
│   ├── retriever.py         TF-IDF retriever
│   ├── embedding_retriever.py, chroma_retriever.py, hybrid_retriever.py, factory.py
│   ├── llm.py               prompts and the Gemini call
│   ├── Guardrails.py        input checks, output checks, grounding check
│   ├── small_talk.py        replies to greetings, thanks and goodbyes
│   ├── logger.py            JSON-lines logging with personal data masked
│   └── config.py            settings (chunk size, top-k, model name)
├── evaluation/              question sets and saved results
├── run_eval.py, compare.py  evaluation runner and results table
├── run_attacks.py           guardrail and prompt-injection tests
└── data/                    sample documents
```


## Version history

- **v1** (`v1-tfidf` tag): single-file terminal bot with TF-IDF retrieval
- **v2**: evaluation set, hybrid retrieval, citations, stronger guardrails, Chroma, web app and deployment

## Tech stack

Python, Gemini API (`google-genai`), scikit-learn (TF-IDF), sentence-transformers, Chroma, pypdf, FastAPI, Streamlit