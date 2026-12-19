import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
papers = json.loads((root / "data/corpus/papers.json").read_text())
questions = [json.loads(line) for line in (root / "evals/golden_questions.jsonl").read_text().splitlines() if line.strip()]
ids = {p["doc_id"] for p in papers}
assert len(ids) == len(papers), "duplicate document IDs"
assert len({q["id"] for q in questions}) == len(questions), "duplicate question IDs"
for q in questions:
    assert set(q["gold_doc_ids"]).issubset(ids), f"unknown gold document in {q['id']}"
    assert q["answerable"] == bool(q["gold_doc_ids"]), f"answerability/gold labels disagree in {q['id']}"
assert all(p["content_type"] == "abstract" for p in papers)
print(f"PASS: {len(papers)} abstract records, {len(questions)} questions, all IDs and labels consistent")
print("NOTE: these are metadata/abstract seed records, not full-text PDFs.")
