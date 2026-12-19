
import json
import pytest

from scripts.run_evaluation import run_evaluation


@pytest.fixture
def evaluation_files(tmp_path):
    questions_path = tmp_path / "questions.jsonl"
    rankings_path = tmp_path / "rankings.json"
    output_path = tmp_path / "report.json"

    questions = [
        {
            "id": "q001",
            "question": "What is RAG?",
            "answerable": True,
            "gold_doc_ids": ["doc_a"],
            "split": "train",
            "origin": "handwritten",
        },
        {
            "id": "q002",
            "question": "What is reranking?",
            "answerable": True,
            "gold_doc_ids": ["doc_b"],
            "split": "dev",
            "origin": "synthetic",
        },
        {
            "id": "q003",
            "question": "What is the production latency?",
            "answerable": False,
            "gold_doc_ids": [],
            "split": "dev",
            "origin": "synthetic",
        },
    ]

    with questions_path.open("w", encoding="utf-8") as file:
        for question in questions:
            file.write(json.dumps(question) + "\n")

    rankings = {
        "q001": ["doc_a", "doc_x"],
        "q002": ["doc_x", "doc_b"],
    }

    rankings_path.write_text(
        json.dumps(rankings),
        encoding="utf-8",
    )

    return questions_path, rankings_path, output_path


def test_evaluation_runner_generates_report(evaluation_files):
    questions, rankings, output = evaluation_files

    report = run_evaluation(
        questions,
        rankings,
        output,
        split="all",
        k_values=(1, 3),
    )

    assert output.exists()
    assert report["metadata"]["total_questions"] == 3
    assert report["metadata"]["answerable_questions"] == 2
    assert report["metadata"]["unanswerable_questions"] == 1
    assert report["metadata"]["evaluated_questions"] == 2

    assert "precision@1" in report["aggregate_metrics"]
    assert "recall@3" in report["aggregate_metrics"]
    assert "ndcg@3" in report["aggregate_metrics"]
    assert "mrr" in report["aggregate_metrics"]


def test_evaluation_runner_excludes_unanswerable_questions(
    evaluation_files,
):
    questions, rankings, output = evaluation_files

    report = run_evaluation(
        questions,
        rankings,
        output,
        split="all",
        k_values=(1, 3),
    )

    evaluated_ids = {
        result["question_id"]
        for result in report["per_query_results"]
    }

    assert evaluated_ids == {"q001", "q002"}
    assert "q003" not in evaluated_ids


def test_evaluation_runner_filters_split(evaluation_files):
    questions, rankings, output = evaluation_files

    report = run_evaluation(
        questions,
        rankings,
        output,
        split="dev",
        k_values=(1, 3),
    )

    assert report["metadata"]["total_questions"] == 2
    assert report["metadata"]["answerable_questions"] == 1
    assert report["metadata"]["unanswerable_questions"] == 1
    assert report["metadata"]["evaluated_questions"] == 1

    assert report["per_query_results"][0]["question_id"] == "q002"


def test_evaluation_runner_detects_missing_rankings(
    evaluation_files,
):
    questions, rankings, output = evaluation_files

    rankings.write_text(
        json.dumps({"q001": ["doc_a"]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing rankings"):
        run_evaluation(
            questions,
            rankings,
            output,
            split="all",
            k_values=(1, 3),
        )
