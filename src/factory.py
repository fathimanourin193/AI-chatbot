"""One place to choose which retriever the bot uses."""


def build_retriever(kind: str, chunks: list[str]):
    """kind is 'tfidf' (keyword search) or 'embeddings' (meaning search)."""
    if kind == "tfidf":
        from src.retriever import Retriever
        return Retriever(chunks)
    if kind == "embeddings":
        from src.embedding_retriever import EmbeddingRetriever
        return EmbeddingRetriever(chunks)
    if kind == "hybrid":
        from src.hybrid_retriever import HybridRetriever
        return HybridRetriever(chunks)
    raise ValueError(f"Unknown retriever: {kind}")
