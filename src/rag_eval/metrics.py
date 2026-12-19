
"""Deterministic retrieval metrics for Module 1.

This module is dependency-free and implements:
- Precision@K
- Recall@K
- Reciprocal Rank
- Mean Reciprocal Rank (MRR@K)
- Binary NDCG@K
- Per-query metric aggregation
"""

from __future__ import annotations

import math


def _validate_k(k: int) -> None:
    """Validate a positive integer cutoff."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")


def recall_at_k(
    relevant: set[str],
    ranked: list[str],
    k: int,
) -> float:
    """Fraction of all relevant documents retrieved in the first k results."""
    _validate_k(k)

    if not relevant:
        return 0.0

    retrieved_relevant = set(ranked[:k]) & relevant

    return len(retrieved_relevant) / len(relevant)


def precision_at_k(
    relevant: set[str],
    ranked: list[str],
    k: int,
) -> float:
    """Fraction of the first k result slots that are relevant."""
    _validate_k(k)

    top_k = ranked[:k]

    relevant_count = sum(
        1 for doc_id in top_k
        if doc_id in relevant
    )

    # The denominator is always k, even if fewer than k
    # results were returned.
    return relevant_count / k


def reciprocal_rank(
    relevant: set[str],
    ranked: list[str],
    k: int | None = None,
) -> float:
    """Return the reciprocal rank of the first relevant result."""
    if k is not None:
        _validate_k(k)
        ranked = ranked[:k]

    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    relevance_sets: list[set[str]],
    ranked_lists: list[list[str]],
    k: int,
) -> float:
    """Calculate mean reciprocal rank across multiple queries."""
    _validate_k(k)

    if len(relevance_sets) != len(ranked_lists):
        raise ValueError(
            "Number of relevance sets must match number of ranked lists."
        )

    if not relevance_sets:
        return 0.0

    scores = [
        reciprocal_rank(relevant, ranked, k)
        for relevant, ranked in zip(relevance_sets, ranked_lists)
    ]

    return sum(scores) / len(scores)


def ndcg_at_k(
    relevant: set[str],
    ranked: list[str],
    k: int,
) -> float:
    """Calculate binary-relevance Normalized Discounted Cumulative Gain."""
    _validate_k(k)

    if not relevant:
        return 0.0

    top_k = ranked[:k]

    # Calculate DCG.
    dcg = 0.0

    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant:
            gain = 1.0
            discount = math.log2(rank + 1)
            dcg += gain / discount

    # Calculate ideal DCG.
    ideal_relevant_count = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_query(
    relevant: set[str],
    ranked: list[str],
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Calculate retrieval metrics for one query at multiple cutoffs."""
    if not k_values:
        raise ValueError("k_values cannot be empty")

    for k in k_values:
        _validate_k(k)

    if len(set(k_values)) != len(k_values):
        raise ValueError("k_values cannot contain duplicates")

    results: dict[str, float] = {}

    for k in k_values:
        results[f"precision@{k}"] = precision_at_k(
            relevant, ranked, k
        )
        results[f"recall@{k}"] = recall_at_k(
            relevant, ranked, k
        )
        results[f"ndcg@{k}"] = ndcg_at_k(
            relevant, ranked, k
        )

    results["mrr"] = reciprocal_rank(relevant, ranked)

    return results
