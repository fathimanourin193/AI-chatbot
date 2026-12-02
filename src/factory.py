"""One place to choose which retriever the bot uses."""


def build_retriever(kind: str, chunks: list[str]):
    """kind is 'tfidf' (keyword search), 'embeddings' (meaning search), 'hybrid' (both),
    'chroma' or 'hybrid-chroma' (the same, with embeddings saved in Chroma)."""
    if kind == "tfidf":
        from src.retriever import Retriever
        return Retriever(chunks)
    if kind == "embeddings":
        from src.embedding_retriever import EmbeddingRetriever
        return EmbeddingRetriever(chunks)
    if kind == "hybrid":
        from src.hybrid_retriever import HybridRetriever
        return HybridRetriever(chunks)
    if kind == "chroma":                     # Phase 6b: meaning search, embeddings saved on disk
        from src.chroma_retriever import ChromaRetriever
        return ChromaRetriever(chunks)
    if kind == "hybrid-chroma":              # Phase 6b: hybrid, with the embeddings saved on disk
        from src.hybrid_retriever import HybridRetriever
        return HybridRetriever(chunks, use_chroma=True)
    raise ValueError(f"Unknown retriever: {kind}")