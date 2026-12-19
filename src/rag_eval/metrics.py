"""TODO: implement deterministic retrieval metrics in Module 1.

Keep this module dependency-free. See tests/test_metrics.py for the behavioral contract.
"""
from __future__ import annotations


def recall_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    """TODO: fraction of all relevant documents present in the first k results."""
    # if there are no relevent docs
    if k <= 0 or not relevant:
        return 0.0
    
    top_k = ranked[:k]
    relevent_count = 0
    
    for doc_id in top_k:
        if doc_id in relevant:
            relevent_count+=1
    return relevent_count / len(relevant)
    


def precision_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    """TODO: fraction of the first k result slots that are relevant."""
    if k <= 0:
        raise ValueError("k must be positive")

    top_k = ranked[:k]

    if not top_k:
        return 0.0

    relevant_count = sum(
        1 for doc_id in top_k
        if doc_id in relevant
    )

    return relevant_count / len(top_k)


def reciprocal_rank(
    relevant: set[str],
    ranked: list[str],
    k: int | None = None,
) -> float:

    if k is not None and k <= 0:
        return 0.0

    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    relevance_sets: list[set[str]],
    ranked_lists: list[list[str]],
    k: int
) -> float:

    if len(relevance_sets) != len(ranked_lists):
        raise ValueError(
            "Number of queries must match."
        )

    if not relevance_sets:
        return 0.0

    scores = []

    for relevant, ranked in zip(
        relevance_sets,
        ranked_lists
    ):
        scores.append(
            reciprocal_rank(relevant, ranked, k)
        )

    return sum(scores) / len(scores) if scores else 0.0


def ndcg_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    """TODO: implement binary-relevance NDCG@k."""
    raise NotImplementedError


def evaluate_query(relevant: set[str], ranked: list[str], k_values=(1, 3, 5)) -> dict[str, float]:
    """TODO: aggregate the metrics above for one query."""
    raise NotImplementedError

# testing both the functions
relevant = {"A", "B", "D"}
ranked = ["C", "A", "E"]
ranked_1 = ["A", "B", "D"]
ranked_2 = ["A"]

relevance_sets = [
    {"A", "B"},
    {"C"},
    {"D", "E"},
    {"F"},
    {"G"}
]

ranked_lists = [
    ["A", "X", "B"],
    ["X", "C", "Y"],
    ["X", "Y", "D"],
    ["F", "X", "Y"],
    ["X", "Y", "Z"]
]

print(
    mean_reciprocal_rank(
        relevance_sets,
        ranked_lists,
        k=3
    )
)

print("Precision:", precision_at_k(relevant, ranked, 3))
print("Recall:", recall_at_k(relevant, ranked, 3))

print("results for ranked_1")
print("Precision:", precision_at_k(relevant, ranked_1, 3))
print("Recall:",recall_at_k(relevant, ranked_1, 3))

print("results for ranked_2")
print("Precision:", precision_at_k(relevant, ranked_2, 3))
print("Recall:",recall_at_k(relevant, ranked_2, 3))