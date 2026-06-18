"""
eval/retrieval_metrics.py

Computes ranking-based retrieval metrics:
  - Precision@k  : of the top-k chunks retrieved, what fraction are relevant?
  - MRR          : Mean Reciprocal Rank — how high does the first relevant chunk rank?
  - NDCG         : Normalized Discounted Cumulative Gain — rewards relevant chunks ranked higher

Why these matter:
  RAGAS context_precision tells you IF the right chunks were retrieved.
  Precision@k, MRR, and NDCG tell you HOW WELL they were ranked.
  A retriever can find the right chunk but rank it 5th — RAGAS won't catch that, these will.

These are the same metrics mentioned in professional RAG audit frameworks
and used by teams building production search systems.
"""

import math
import numpy as np


def _is_relevant(chunk: str, ground_truth: str, threshold: float = 0.3) -> bool:
    """
    Simple relevance check: does this chunk share enough words with the ground truth?
    In production you'd use an LLM judge — this keeps the demo dependency-free.
    """
    chunk_words = set(chunk.lower().split())
    truth_words = set(ground_truth.lower().split())
    if not truth_words:
        return False
    overlap = chunk_words & truth_words
    return len(overlap) / len(truth_words) >= threshold


def precision_at_k(retrieved_chunks: list[str], ground_truth: str, k: int = 3) -> float:
    """
    Precision@k: fraction of top-k retrieved chunks that are relevant.

    Score = (number of relevant chunks in top-k) / k

    Example:
      k=3, 2 relevant chunks in top 3 → Precision@3 = 0.67
    """
    top_k = retrieved_chunks[:k]
    relevant_count = sum(1 for chunk in top_k if _is_relevant(chunk, ground_truth))
    return round(relevant_count / k, 4)


def mean_reciprocal_rank(retrieved_chunks: list[str], ground_truth: str) -> float:
    """
    MRR: 1 / rank of the first relevant chunk retrieved.

    Example:
      First relevant chunk is at rank 1 → MRR = 1.0
      First relevant chunk is at rank 2 → MRR = 0.5
      First relevant chunk is at rank 3 → MRR = 0.33
      No relevant chunk found           → MRR = 0.0

    MRR rewards systems that surface a good answer first.
    """
    for rank, chunk in enumerate(retrieved_chunks, start=1):
        if _is_relevant(chunk, ground_truth):
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(retrieved_chunks: list[str], ground_truth: str, k: int = 3) -> float:
    """
    NDCG@k: Normalized Discounted Cumulative Gain.

    Rewards retrieving relevant chunks AND ranking them high.
    A relevant chunk at rank 1 contributes more than one at rank 3.

    Score is normalized against the ideal ranking (all relevant chunks at top).
    Range: 0.0 (worst) to 1.0 (perfect).
    """
    relevances = [
        1.0 if _is_relevant(chunk, ground_truth) else 0.0
        for chunk in retrieved_chunks[:k]
    ]

    # DCG: sum of rel_i / log2(rank + 1)
    dcg = sum(
        rel / math.log2(rank + 2)
        for rank, rel in enumerate(relevances)
    )

    # Ideal DCG: all relevant chunks sorted to top
    ideal = sorted(relevances, reverse=True)
    idcg = sum(
        rel / math.log2(rank + 2)
        for rank, rel in enumerate(ideal)
    )

    if idcg == 0:
        return 0.0
    return round(dcg / idcg, 4)


def compute_all(
    retrieved_chunks: list[str],
    ground_truth: str,
    k: int = 2,
) -> dict:
    """
    Compute all three retrieval metrics for one test case.

    Returns:
        {
            "precision_at_k": float,
            "mrr": float,
            "ndcg_at_k": float,
            "k": int
        }
    """
    return {
        f"precision_at_{k}": precision_at_k(retrieved_chunks, ground_truth, k),
        "mrr": mean_reciprocal_rank(retrieved_chunks, ground_truth),
        f"ndcg_at_{k}": ndcg_at_k(retrieved_chunks, ground_truth, k),
        "k": k,
    }
