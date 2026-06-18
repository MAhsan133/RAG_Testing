"""
rag/retriever.py

Embeds text chunks using OpenAI, then retrieves the most
relevant chunks for a given query using cosine similarity.

Why embeddings?
  - Keyword search misses synonyms ("password reset" vs "change credentials")
  - Embeddings understand meaning, not just words
  - Cosine similarity finds chunks closest in meaning to the query
"""

import numpy as np
from openai import OpenAI


EMBEDDING_MODEL = "text-embedding-3-small"


def _embed(texts: list[str], api_key: str) -> np.ndarray:
    """Get embeddings for a list of texts from OpenAI."""
    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = [item.embedding for item in response.data]
    return np.array(vectors, dtype=np.float32)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between one vector and a matrix of vectors."""
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
    return b_norm @ a_norm


def build_index(chunks: list[str], api_key: str) -> tuple[list[str], np.ndarray]:
    """
    Embed all chunks and return them with their embedding matrix.

    Returns:
        (chunks, embeddings_matrix)
    """
    embeddings = _embed(chunks, api_key)
    return chunks, embeddings


def retrieve(
    query: str,
    chunks: list[str],
    embeddings: np.ndarray,
    api_key: str,
    top_k: int = 3,
) -> list[str]:
    """
    Find the top_k chunks most relevant to the query.

    Args:
        query      : the user's question
        chunks     : all text chunks from the PDF
        embeddings : pre-computed embedding matrix for all chunks
        api_key    : OpenAI API key
        top_k      : number of chunks to return

    Returns:
        List of the most relevant chunk strings
    """
    query_embedding = _embed([query], api_key)[0]
    scores = _cosine_similarity(query_embedding, embeddings)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]
