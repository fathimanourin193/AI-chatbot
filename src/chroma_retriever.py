"""Phase 6b: meaning search (embeddings) stored in a Chroma vector database.

EmbeddingRetriever (Phase 3) keeps the embeddings in memory and throws them
away when the program stops, so every start re-embeds the whole document.

ChromaRetriever saves them on disk, in the chroma_db/ folder:
  - each document gets its own "collection" (like a table), named after a
    fingerprint (hash) of its chunks
  - the first time, the chunks are embedded and saved
  - the next time the SAME document is loaded (same chunks), the saved
    embeddings are reused, so nothing is embedded again

Same shape as the other retrievers (constructor + retrieve()), so nothing
else in the bot has to change.
"""

import hashlib

from src.config import TOP_K
from src.embedding_retriever import EMBEDDING_MODEL, _get_model

CHROMA_DIR = "chroma_db"
_client = None


def _get_client():
    """Open the database folder once and reuse the connection."""
    global _client
    if _client is None:
        try:
            import chromadb
        except ImportError:
            raise SystemExit("chromadb is not installed. Run:\n  python -m pip install chromadb")
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _client


def _fingerprint(chunks: list[str], model_name: str) -> str:
    """Same chunks + same model -> same name, so a document is recognised again."""
    h = hashlib.sha256(model_name.encode())
    for chunk in chunks:
        h.update(b"\x00" + chunk.encode("utf-8"))
    return "docuqa-" + h.hexdigest()[:32]


class ChromaRetriever:
    def __init__(self, chunks: list[str], model_name: str = EMBEDDING_MODEL):
        self.chunks = chunks
        self.model = _get_model(model_name)
        self.collection = _get_client().get_or_create_collection(
            name=_fingerprint(chunks, model_name),
            metadata={"hnsw:space": "cosine"},     # compare by cosine similarity, like Phase 3
        )
        self.reused = self.collection.count() == len(chunks)
        if not self.reused:                        # new document (or an incomplete earlier save)
            if self.collection.count():
                self.collection.delete(ids=self.collection.get()["ids"])
            vectors = self.model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
            self.collection.add(
                ids=[f"chunk-{i}" for i in range(len(chunks))],
                documents=chunks,
                embeddings=[v.tolist() for v in vectors],
            )

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[str]:
        query_vec = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        result = self.collection.query(query_embeddings=[query_vec.tolist()],
                                       n_results=min(top_k, len(self.chunks)))
        # Like EmbeddingRetriever, this always returns top_k chunks, best first
        return result["documents"][0]