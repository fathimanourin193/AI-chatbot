"""Phase 3: retrieve by MEANING (embeddings) instead of exact words (TF-IDF).

An embedding model turns every chunk, and every question, into a list of
numbers. Texts with similar meaning get similar numbers, so
"Is it safe to swim in the sea?" can find "not resistant to salt water".

This class has the same shape as the TF-IDF Retriever (same constructor,
same retrieve() method), so the rest of the code does not change.
"""

import numpy as np

from src.config import TOP_K

# Small, free model that runs on your own computer (no API key, no quota).
# It is downloaded once, the first time you use it (about 90 MB).
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_model_cache = {}


def _get_model(name: str):
    """Load the model once and reuse it (loading takes a few seconds)."""
    if name not in _model_cache:
        try:
            from sentence_transformers import SentenceTransformer  # imported here so TF-IDF users don't need it
        except ImportError:
            raise SystemExit(
                "sentence-transformers is not installed. Run:\n"
                "  python -m pip install sentence-transformers"
            )
        _model_cache[name] = SentenceTransformer(name)
    return _model_cache[name]


class EmbeddingRetriever:
    def __init__(self, chunks: list[str], model_name: str = EMBEDDING_MODEL):
        self.chunks = chunks
        self.model = _get_model(model_name)
        # one row of numbers per chunk; normalized so a dot product = cosine similarity
        self.vectors = self.model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[str]:
        query_vec = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = self.vectors @ query_vec            # similarity of the question to every chunk
        top_indices = np.argsort(scores)[::-1][:top_k]
        # Unlike TF-IDF, this always returns top_k chunks, even for off-topic
        # questions. Phase 4 adds a minimum-score rule to fix that.
        return [self.chunks[i] for i in top_indices]