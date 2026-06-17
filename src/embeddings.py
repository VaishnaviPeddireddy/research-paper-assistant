"""
embeddings.py
-------------
Converts text chunks into numerical vectors (embeddings) using
the all-MiniLM-L6-v2 model from Sentence Transformers.

Embeddings capture semantic meaning — similar sentences get
similar vectors, which powers semantic search in ChromaDB.

Model: all-MiniLM-L6-v2 (~80MB, runs on CPU, no GPU needed)
"""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

# Lightweight, free embedding model — downloaded once on first use
MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Load and cache the embedding model.

    lru_cache ensures the model is loaded only once per session,
    saving memory and startup time on subsequent calls.
    """
    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Generate embedding vectors for a list of text strings.

    Args:
        texts: List of chunk strings to embed.

    Returns:
        List of embedding vectors (each is a list of floats).
    """
    if not texts:
        return []

    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """
    Generate a single embedding vector for a search query.

    Args:
        query: User question or keyword search string.

    Returns:
        Embedding vector as a list of floats.
    """
    model = get_embedding_model()
    embedding = model.encode([query], show_progress_bar=False)
    return embedding[0].tolist()
