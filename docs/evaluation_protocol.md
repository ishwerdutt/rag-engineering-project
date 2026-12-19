# Module 1 — Evaluation protocol (draft)

## Evaluation unit

For the seed exercise, the unit is a **paper abstract/document ID**. When we ingest full PDFs, we will add a separate chunk-level relevance annotation rather than silently reusing document-level labels as chunk labels.

## Labels

- `answerable=true`: at least one corpus item contains sufficient evidence for the requested answer.
- `answerable=false`: the current corpus does not contain sufficient evidence. This does not mean the fact is false in the world.
- `gold_doc_ids`: all documents judged relevant to answering the question, not merely one plausible source.
- `reference_answer`: concise expected answer, grounded only in the current corpus.
- `origin`: `handwritten` or `synthetic`; synthetic items must be manually audited before being used for final reporting.
- `split`: `train` or `dev`; do not tune prompts or thresholds on a held-out test set.

## Human annotation procedure

For every question, an annotator should:

1. Read the source abstract or paper, not just its title.
2. Decide whether the corpus contains enough evidence to answer.
3. List every paper that materially supports the answer.
4. Write a short reference answer and, after full-text ingestion, record supporting page/section/paragraph spans.
5. Record ambiguity and disagreements instead of forcing a label.

## Metric definitions

- Recall@k = relevant retrieved documents in top k / all relevant documents.
- Precision@k = relevant retrieved documents in top k / k result slots.
- MRR = reciprocal rank of the first relevant result, averaged across questions at aggregation time.
- NDCG@k = discounted cumulative gain normalized by the ideal ranking. The initial implementation uses binary relevance.

Unanswerable questions have no relevant document IDs. Do not score their retrieval recall as if an empty set were a perfect retrieval result. Evaluate abstention separately once a system exists.

## Judge calibration plan

LLM-as-judge is not ground truth. Before using it for broad scoring:

1. Select a small stratified sample of answer/context pairs.
2. Have the project owner label each dimension with a written rubric.
3. Run the judge with deterministic settings and structured output.
4. Compare judge labels/scores with human labels (agreement, confusion matrix, and disagreement review).
5. Revise the rubric and repeat; report disagreement, not only average score.
6. Keep judge calls opt-in and within the Module 1 USD 0.50 cap.

## Current limitation

The initial corpus contains abstracts only. It cannot support claims about detailed methods, experimental tables, exact latency, implementation details, or results not present in those abstracts.
