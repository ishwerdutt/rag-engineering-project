
import pytest

from rag_eval.metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
    ndcg_at_k,
    evaluate_query,
)


def test_recall_at_k():
    assert recall_at_k({"a", "b"}, ["x", "a", "b"], 2) == 0.5


def test_precision_at_k():
    assert precision_at_k({"a"}, ["a", "x", "y"], 2) == 0.5


def test_precision_with_fewer_results_than_k():
    assert precision_at_k({"a"}, ["a"], 3) == pytest.approx(1 / 3)


def test_recall_with_duplicate_documents():
    assert recall_at_k({"a", "b"}, ["a", "a", "x"], 3) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank({"b"}, ["a", "b", "c"]) == 0.5


def test_reciprocal_rank_no_relevant_document():
    assert reciprocal_rank({"a"}, ["x", "y", "z"]) == 0.0


def test_mrr():
    relevance_sets = [
        {"a", "b"},
        {"c"},
        {"d"},
    ]

    ranked_lists = [
        ["a", "x", "b"],
        ["x", "c", "y"],
        ["x", "y", "d"],
    ]

    expected = (1.0 + 0.5 + (1 / 3)) / 3

    assert mean_reciprocal_rank(
        relevance_sets, ranked_lists, 3
    ) == pytest.approx(expected)


def test_mrr_empty_collection():
    assert mean_reciprocal_rank([], [], 3) == 0.0


def test_mrr_mismatched_lengths():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([{"a"}], [], 3)


def test_ndcg_perfect_ranking():
    assert ndcg_at_k({"a", "b"}, ["a", "b", "x"], 3) == pytest.approx(1.0)


def test_ndcg_reversed_ranking():
    score = ndcg_at_k({"a", "b"}, ["x", "b", "a"], 3)
    assert 0.0 < score < 1.0


def test_empty_relevance():
    assert recall_at_k(set(), ["a"], 3) == 0.0
    assert ndcg_at_k(set(), ["a"], 3) == 0.0


@pytest.mark.parametrize("k", [0, -1, -5])
def test_metrics_reject_nonpositive_k(k):
    with pytest.raises(ValueError):
        precision_at_k({"a"}, ["a"], k)

    with pytest.raises(ValueError):
        recall_at_k({"a"}, ["a"], k)

    with pytest.raises(ValueError):
        ndcg_at_k({"a"}, ["a"], k)

    with pytest.raises(ValueError):
        reciprocal_rank({"a"}, ["a"], k)


def test_evaluate_query():
    result = evaluate_query(
        {"a", "b"},
        ["x", "a", "b"],
        (1, 3),
    )

    assert result["precision@1"] == 0.0
    assert result["recall@1"] == 0.0
    assert result["precision@3"] == pytest.approx(2 / 3)
    assert result["recall@3"] == 1.0
    assert result["mrr"] == 0.5
