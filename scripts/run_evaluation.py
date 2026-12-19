
"""Run deterministic retrieval evaluation against golden questions."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from rag_eval.metrics import evaluate_query


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL records."""
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

    return records


def load_rankings(path: Path) -> dict[str, list[str]]:
    """Load query ID -> ranked document IDs."""
    with path.open("r", encoding="utf-8") as file:
        rankings = json.load(file)

    if not isinstance(rankings, dict):
        raise ValueError("Rankings file must contain a JSON object.")

    for query_id, ranked_docs in rankings.items():
        if not isinstance(query_id, str):
            raise ValueError("Every query ID must be a string.")

        if not isinstance(ranked_docs, list):
            raise ValueError(
                f"Rankings for {query_id} must be a list."
            )

        if not all(isinstance(doc_id, str) for doc_id in ranked_docs):
            raise ValueError(
                f"Every document ID for {query_id} must be a string."
            )

        if len(ranked_docs) != len(set(ranked_docs)):
            raise ValueError(
                f"Duplicate document IDs found for {query_id}."
            )

    return rankings


def sha256_file(path: Path) -> str:
    """Calculate SHA256 hash of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_questions(questions: list[dict]) -> None:
    """Validate required fields and unique question IDs."""
    seen_ids = set()

    required_fields = {
        "id",
        "question",
        "answerable",
        "gold_doc_ids",
    }

    for question in questions:
        missing = required_fields - question.keys()

        if missing:
            raise ValueError(
                f"Question is missing fields: {sorted(missing)}"
            )

        query_id = question["id"]

        if not isinstance(query_id, str) or not query_id:
            raise ValueError("Question IDs must be non-empty strings.")

        if query_id in seen_ids:
            raise ValueError(f"Duplicate question ID: {query_id}")

        seen_ids.add(query_id)

        if not isinstance(question["answerable"], bool):
            raise ValueError(
                f"Invalid answerable value for {query_id}."
            )

        if not isinstance(question["gold_doc_ids"], list):
            raise ValueError(
                f"gold_doc_ids must be a list for {query_id}."
            )

        if not all(
            isinstance(doc_id, str)
            for doc_id in question["gold_doc_ids"]
        ):
            raise ValueError(
                f"Invalid gold document ID for {query_id}."
            )

        if question["answerable"] and not question["gold_doc_ids"]:
            raise ValueError(
                f"Answerable question {query_id} has no gold documents."
            )

        if not question["answerable"] and question["gold_doc_ids"]:
            raise ValueError(
                f"Unanswerable question {query_id} has gold documents."
            )


def aggregate_metrics(
    per_query_results: list[dict],
) -> dict[str, float]:
    """Calculate macro-average metrics across queries."""
    totals = defaultdict(float)

    if not per_query_results:
        return {}

    for result in per_query_results:
        for metric, value in result["metrics"].items():
            totals[metric] += value

    count = len(per_query_results)

    return {
        metric: round(total / count, 6)
        for metric, total in sorted(totals.items())
    }


def run_evaluation(
    questions_path: Path,
    rankings_path: Path,
    output_path: Path,
    split: str,
    k_values: tuple[int, ...],
) -> dict:
    """Run retrieval evaluation and save a JSON report."""

    questions = load_jsonl(questions_path)
    rankings = load_rankings(rankings_path)

    validate_questions(questions)

    if split != "all":
        questions = [
            question
            for question in questions
            if question.get("split") == split
        ]

    answerable_questions = [
        question
        for question in questions
        if question["answerable"]
    ]

    expected_ids = {
        question["id"]
        for question in answerable_questions
    }

    missing_ids = expected_ids - rankings.keys()

    if missing_ids:
        raise ValueError(
            "Missing rankings for answerable questions: "
            f"{sorted(missing_ids)}"
        )

    per_query_results = []

    for question in answerable_questions:
        query_id = question["id"]
        relevant = set(question["gold_doc_ids"])
        ranked = rankings[query_id]

        metrics = evaluate_query(
            relevant=relevant,
            ranked=ranked,
            k_values=k_values,
        )

        per_query_results.append({
            "question_id": query_id,
            "split": question.get("split"),
            "origin": question.get("origin"),
            "metrics": {
                key: round(value, 6)
                for key, value in metrics.items()
            },
        })

    report = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "evaluation_split": split,
            "total_questions": len(questions),
            "answerable_questions": len(answerable_questions),
            "unanswerable_questions": sum(
                not question["answerable"]
                for question in questions
            ),
            "evaluated_questions": len(per_query_results),
            "k_values": list(k_values),
            "questions_sha256": sha256_file(questions_path),
            "rankings_sha256": sha256_file(rankings_path),
            "ranking_source": rankings_path.name,
        },
        "aggregate_metrics": aggregate_metrics(per_query_results),
        "per_query_results": per_query_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval rankings."
    )

    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "evals/golden_questions.jsonl",
    )

    parser.add_argument(
        "--rankings",
        type=Path,
        required=True,
        help="JSON file containing query ID -> ranked document IDs.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "evals/reports/evaluation_report.json",
    )

    parser.add_argument(
        "--split",
        choices=["train", "dev", "all"],
        default="all",
    )

    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[1, 3, 5],
    )

    args = parser.parse_args()

    report = run_evaluation(
        questions_path=args.questions,
        rankings_path=args.rankings,
        output_path=args.output,
        split=args.split,
        k_values=tuple(args.k),
    )

    print("\n========== RETRIEVAL EVALUATION ==========")

    print("\nAggregate metrics:")

    for metric, value in report["aggregate_metrics"].items():
        print(f"{metric:15s}: {value:.4f}")

    print("\nMetadata:")
    print(json.dumps(report["metadata"], indent=2))

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
