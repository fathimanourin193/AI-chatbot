"""Phase 3b: HYBRID retrieval = keyword search (TF-IDF) + meaning search (embeddings).

Why: they fail on different questions.
  TF-IDF     is strong on exact words and numbers ("PIN", "force restart")
             but blind to reworded questions ("swimming in the sea").
  Embeddings is strong on meaning
             but can drift on very specific words.

How the two lists are combined: Reciprocal Rank Fusion (RRF).
Each retriever ranks all chunks. A chunk earns 1 / (60 + rank) points from each
list, and the chunks with the most total points win. Chunks that rank well in
BOTH lists rise to the top. RRF only uses ranks, so there is no need to make
TF-IDF scores and embedding scores comparable.
"""

from src.config import TOP_K
from src.retriever import Retriever
from src.embedding_retriever import EmbeddingRetriever

RRF_K = 60  # standard constant; a bigger value flattens the difference between ranks


class HybridRetriever:
    def __init__(self, chunks: list[str],use_chroma: bool = False):
        self.chunks = chunks
        self.keyword = Retriever(chunks)
        self.meaning = None
        if use_chroma:                          # Phase 6b: embeddings saved in Chroma
            try:
                from src.chroma_retriever import ChromaRetriever
                self.meaning = ChromaRetriever(chunks)
            except (Exception, SystemExit) as e:  # Chroma missing or broken: keep working without it
                print(f"(Chroma unavailable, using in-memory embeddings instead: {e})")
        if self.meaning is None:
            self.meaning = EmbeddingRetriever(chunks)
        self.position = {}                      # chunk text -> its index
        for i, chunk in enumerate(chunks):
            self.position.setdefault(chunk, i)
        

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[str]:
        n = len(self.chunks)
        points = {}                             # chunk index -> total RRF points
        for ranked in (self.keyword.retrieve(query, n), self.meaning.retrieve(query, n)):
            for rank, chunk in enumerate(ranked, start=1):
                i = self.position[chunk]
                points[i] = points.get(i, 0.0) + 1.0 / (RRF_K + rank)
        best = sorted(points, key=points.get, reverse=True)[:top_k]
        return [self.chunks[i] for i in best]