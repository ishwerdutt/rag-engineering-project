"""TODO: implement deterministic retrieval metrics in Module 1.

Keep this module dependency-free. See tests/test_metrics.py for the behavioral contract.
"""
from __future__ import annotations


def recall_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    """TODO: fraction of all relevant documents present in the first k results."""
    raise NotImplementedError


def precision_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    """TODO: fraction of the first k result slots that are relevant."""
    raise NotImplementedError


def reciprocal_rank(relevant: set[str], ranked: list[str]) -> float:
    """TODO: reciprocal of the rank of the first relevant result; zero if absent."""
    raise NotImplementedError


def ndcg_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    """TODO: implement binary-relevance NDCG@k."""
    raise NotImplementedError


def evaluate_query(relevant: set[str], ranked: list[str], k_values=(1, 3, 5)) -> dict[str, float]:
    """TODO: aggregate the metrics above for one query."""
    raise NotImplementedError
