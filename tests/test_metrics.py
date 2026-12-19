import pytest
from rag_eval.metrics import recall_at_k, precision_at_k, reciprocal_rank, ndcg_at_k


def test_recall_at_k():
    assert recall_at_k({"a", "b"}, ["x", "a", "b"], 2) == 0.5


def test_precision_at_k():
    assert precision_at_k({"a"}, ["a", "x", "y"], 2) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank({"b"}, ["a", "b", "c"]) == 0.5


def test_ndcg_perfect_ranking():
    assert ndcg_at_k({"a", "b"}, ["a", "b", "x"], 3) == pytest.approx(1.0)


def test_empty_relevance():
    assert recall_at_k(set(), ["a"], 3) == 0.0
    assert ndcg_at_k(set(), ["a"], 3) == 0.0


def test_precision_rejects_nonpositive_k():
    with pytest.raises(ValueError):
        precision_at_k({"a"}, ["a"], 0)
