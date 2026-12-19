# Learning Log

## Project decisions
- Corpus direction: arXiv papers about RAG and RAG evaluation.
- Initial corpus unit: paper abstract/document, before full-text parsing and chunking.
- Evaluation-first: no retriever, vector DB, generator, or API judge is implemented in Module 1.
- API budget: USD 5 total; Module 1 judge-call allocation capped at USD 0.50 pending model choice and token accounting.
- Initial evaluation labels are document-level relevance labels. We will revise the unit to chunk-level when ingestion begins.

## Corpus status (2026-12-19)
- Seed metadata/abstract records: 4.
- Full PDF downloads: NOT completed in this execution environment because outbound DNS/network access failed.
- Sanity checks: unique document IDs, unique question IDs, gold IDs resolve, answerability agrees with gold labels.
- Do not treat the seed abstract records as a full-text corpus. Run `python scripts/fetch_arxiv_pdfs.py` locally to download PDFs, then record sizes/checksums in the next corpus audit.

## Evaluation experiments
| Experiment | Dataset | Metric | Result | Notes |
|---|---:|---|---:|---|
| Seed validation | 4 abstract records / 12 questions | schema integrity | PASS | No retrieval system evaluated yet. |

## Mistakes / risks to watch
- Abstract-only evidence cannot support detailed method, table, ablation, or implementation questions.
- Synthetic questions can leak wording from abstracts; retain handwritten questions and manually audit every synthetic item.
- LLM-as-judge scores are not ground truth; calibrate against human labels.

## Next
1. Download and inspect the PDF corpus locally.
2. Expand and manually label the golden set (target 30-50 questions for first usable baseline).
3. Implement retrieval metric aggregation and human-vs-judge calibration before any RAG pipeline is built.
