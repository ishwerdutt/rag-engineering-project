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


# Module 1 — Evaluation Foundation for Retrieval-Augmented Generation

**Project:** Research Intelligence & Knowledge Assistant  
**Module:** 01 — Evaluation Foundation  
**Focus:** Retrieval Metrics, Golden Dataset, Evaluation Runner and Reproducibility

---

# 1. Introduction

## 1.1 Why do we need evaluation?

When building a Retrieval-Augmented Generation (RAG) system, we need a reliable way to determine whether the system is actually improving.

Consider a research assistant that answers questions using a collection of research papers.

A user asks:

> Which paper proposes claim-level entailment checking to diagnose retrieval and generation errors?

The system retrieves three document chunks and passes them to an LLM.

Several things can go wrong:

- The correct paper might not be retrieved.
- The correct paper might be retrieved but ranked too low.
- Retrieved passages might discuss the topic without providing the necessary evidence.
- The LLM might generate an incorrect answer despite retrieving the correct evidence.
- The answer might contain citations that do not support its claims.

Consequently, evaluating only the final generated answer is insufficient.

We need to evaluate individual components of the RAG pipeline.

## 1.2 RAG evaluation dimensions

A RAG system has multiple independently measurable components.

| Component | What we evaluate |
|---|---|
| Retrieval | Whether relevant documents are retrieved |
| Ranking | Whether relevant documents appear near the top |
| Generation | Whether the answer is correct and useful |
| Faithfulness | Whether generated claims are supported by retrieved evidence |
| Citation quality | Whether citations actually support the claims |
| Abstention | Whether the system refuses to answer when evidence is insufficient |
| Performance | Latency, throughput and computational cost |

In Module 1, we focus on the retrieval evaluation foundation.

Generation quality, faithfulness and abstention will be evaluated in later modules.

---

# 2. Understanding Retrieval Evaluation

## 2.1 Important terminology

Before studying the metrics, understand these terms.

**Query:** The question submitted by the user.

**Relevant document:** A document that contains evidence useful for answering the query.

**Ranked list:** Documents returned by the retrieval system, ordered by relevance score.

**Top-K:** The first K documents in a ranked list.

**Ground truth:** The manually established relevance information used to evaluate retrieval.

Consider the following example:

```python
query = "What is retrieval augmented generation?"

relevant_documents = {
    "paper_001",
    "paper_003",
}

ranked_documents = [
    "paper_002",
    "paper_001",
    "paper_004",
    "paper_003",
]
```

The retrieval system returned four documents.

However, only `paper_001` and `paper_003` are relevant.

For K = 3:

```text
Rank 1: paper_002  -> Irrelevant
Rank 2: paper_001  -> Relevant
Rank 3: paper_004  -> Irrelevant
Rank 4: paper_003  -> Relevant
```

This is the foundation for understanding retrieval metrics.

---

# 3. Precision@K

## 3.1 What does Precision@K measure?

Precision@K measures the fraction of retrieved results in the first K positions that are relevant.

In simple terms:

> Out of the first K documents returned by the retriever, how many are relevant?

Mathematical definition:

\[
Precision@K =
\frac{\text{Relevant documents in top K}}
{K}
\]

## 3.2 Example

Suppose:

```python
relevant = {"A", "B", "D"}

ranked = ["C", "A", "E", "B", "D"]
```

For K = 3:

```text
Top 3 = ["C", "A", "E"]

C -> Irrelevant
A -> Relevant
E -> Irrelevant
```

Therefore:

\[
Precision@3 = \frac{1}{3} = 0.3333
\]

For K = 5:

```text
Top 5 = ["C", "A", "E", "B", "D"]
```

Three documents are relevant.

\[
Precision@5 = \frac{3}{5} = 0.6
\]

## 3.3 Important edge case: fewer than K results

Suppose:

```python
relevant = {"A", "B", "D"}
ranked = ["A"]
k = 3
```

Only one result was returned.

The correct calculation is:

\[
Precision@3 = \frac{1}{3}
\]

Not 1.0.

**Important:** The denominator is always K, even when fewer than K documents are returned.

Missing result positions count as non-relevant.

## 3.4 Python implementation

```python
def precision_at_k(
    relevant: set[str],
    ranked: list[str],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    top_k = ranked[:k]

    relevant_count = sum(
        1 for doc_id in top_k
        if doc_id in relevant
    )

    return relevant_count / k
```

## 3.5 Interpretation

| Precision@K | Interpretation |
|---|---|
| 1.0 | Every result position is relevant |
| 0.8 | 80% of result positions are relevant |
| 0.5 | Half of the result positions are relevant |
| 0.0 | No relevant documents were retrieved |

Precision is particularly useful when irrelevant context can confuse the generation model or increase context-window consumption.

---

# 4. Recall@K

## 4.1 What does Recall@K measure?

Recall@K measures how many of all known relevant documents were retrieved within the first K results.

In simple terms:

> Out of all the documents that should have been retrieved, how many did the retriever actually find?

Mathematical definition:

\[
Recall@K =
\frac{\text{Relevant documents retrieved in top K}}
{\text{Total relevant documents}}
\]

## 4.2 Example

Suppose:

```python
relevant = {"A", "B", "D"}

ranked = ["C", "A", "E", "B", "D"]
```

For K = 3:

```text
Top 3 = ["C", "A", "E"]

Relevant documents retrieved = {"A"}
Total relevant documents = 3
```

Therefore:

\[
Recall@3 = \frac{1}{3} = 0.3333
\]

For K = 5:

```text
Top 5 = ["C", "A", "E", "B", "D"]
```

All three relevant documents are retrieved.

\[
Recall@5 = \frac{3}{3} = 1.0
\]

## 4.3 Python implementation

```python
def recall_at_k(
    relevant: set[str],
    ranked: list[str],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant:
        return 0.0

    retrieved_relevant = set(ranked[:k]) & relevant

    return len(retrieved_relevant) / len(relevant)
```

The set intersection ensures that duplicate document IDs do not inflate the recall score.

## 4.4 Precision versus Recall

Consider the following:

```python
relevant = {"A", "B", "D"}
ranked = ["C", "A", "E"]
```

At K = 3:

\[
Precision@3 = \frac{1}{3}
\]

\[
Recall@3 = \frac{1}{3}
\]

They happen to be equal in this example, but they measure different things.

| Precision | Recall |
|---|---|
| Measures retrieval quality among returned results | Measures coverage of all relevant documents |
| Penalizes irrelevant results | Penalizes missed relevant documents |
| Answers: How many returned results are relevant? | Answers: How many relevant documents did we find? |

### Why both matter in RAG

High recall helps ensure that important evidence is not missed.

High precision helps ensure that the generation model receives useful context instead of unnecessary information.

A RAG system needs to balance both.

---

# 5. Reciprocal Rank (RR)

## 5.1 Why do we need Reciprocal Rank?

Precision and recall do not fully explain the ordering of relevant documents.

Consider two retrieval systems.

System A:

```text
Rank 1: Irrelevant
Rank 2: Relevant
Rank 3: Irrelevant
Rank 4: Relevant
```

System B:

```text
Rank 1: Relevant
Rank 2: Irrelevant
Rank 3: Irrelevant
Rank 4: Relevant
```

Both retrieve two relevant documents.

However, System B places its first relevant result at the top.

For a user or a RAG pipeline that consumes only a few top-ranked passages, this distinction matters.

Reciprocal Rank measures the position of the first relevant document.

## 5.2 Mathematical definition

\[
RR = \frac{1}{\text{Rank of first relevant document}}
\]

If the first relevant document is at rank 1:

\[
RR = \frac{1}{1} = 1
\]

If it is at rank 2:

\[
RR = \frac{1}{2} = 0.5
\]

If it is at rank 5:

\[
RR = \frac{1}{5} = 0.2
\]

If no relevant document is retrieved:

\[
RR = 0
\]

## 5.3 Python implementation

```python
def reciprocal_rank(
    relevant: set[str],
    ranked: list[str],
    k: int | None = None,
) -> float:

    if k is not None:
        if k <= 0:
            raise ValueError("k must be positive")

        ranked = ranked[:k]

    for rank, doc_id in enumerate(ranked, start=1):

        if doc_id in relevant:
            return 1.0 / rank

    return 0.0
```

The optional K parameter allows cutoff-based reciprocal rank.

Without K, the function searches the entire ranked list.

---

# 6. Mean Reciprocal Rank (MRR)

## 6.1 What is MRR?

Reciprocal Rank evaluates one query.

But a retrieval system needs to be evaluated over multiple queries.

Mean Reciprocal Rank calculates the average reciprocal rank across a collection of queries.

Mathematical definition:

\[
MRR = \frac{1}{N}
\sum_{i=1}^{N} RR_i
\]

Where:

- N = number of queries.
- RR_i = reciprocal rank for query i.

## 6.2 Numerical example

Suppose we evaluate five queries.

| Query | Rank of first relevant result | Reciprocal Rank |
|---|---:|---:|
| Q1 | 1 | 1.0 |
| Q2 | 2 | 0.5 |
| Q3 | 3 | 0.3333 |
| Q4 | 1 | 1.0 |
| Q5 | Not found | 0.0 |

Then:

\[
MRR =
\frac{1+0.5+0.3333+1+0}{5}
\]

\[
MRR \approx 0.5667
\]

## 6.3 Python implementation

```python
def mean_reciprocal_rank(
    relevance_sets: list[set[str]],
    ranked_lists: list[list[str]],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    if len(relevance_sets) != len(ranked_lists):
        raise ValueError("Number of queries must match.")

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

    return sum(scores) / len(scores)
```

## 6.4 When is MRR useful?

MRR is especially useful when the first relevant result is important.

For example:

- Search engines.
- Question-answering systems.
- Research-paper retrieval.
- FAQ retrieval.
- RAG pipelines that consume a limited number of top-ranked passages.

**Limitation:** MRR ignores the positions of relevant documents after the first relevant result.

That is why we also need NDCG.

---

# 7. Normalized Discounted Cumulative Gain (NDCG)

## 7.1 Why do we need NDCG?

Suppose we have two ranked lists:

```text
Ranking A:
Relevant, Irrelevant, Relevant, Irrelevant

Ranking B:
Relevant, Relevant, Irrelevant, Irrelevant
```

Both contain two relevant documents.

But Ranking B is better because relevant documents appear earlier.

NDCG evaluates ranking quality while assigning greater importance to higher positions.

It also supports graded relevance, which allows documents to have different levels of usefulness.

In this project, we initially implement binary relevance.

## 7.2 Understanding DCG

Discounted Cumulative Gain (DCG) measures the usefulness of a ranked list.

For binary relevance:

\[
DCG@K =
\sum_{i=1}^{K}
\frac{rel_i}{\log_2(i+1)}
\]

Where:

- \(rel_i\) = relevance of the document at rank i.
- Relevant document = 1.
- Irrelevant document = 0.
- Higher-ranked documents receive less discount.

The logarithmic discount reduces the contribution of documents appearing lower in the ranking.

## 7.3 Example

Consider:

```text
Rank 1: Relevant
Rank 2: Irrelevant
Rank 3: Relevant
```

Relevance scores:

\[
[1,0,1]
\]

Therefore:

\[
DCG@3 =
\frac{1}{\log_2(2)}
+
\frac{0}{\log_2(3)}
+
\frac{1}{\log_2(4)}
\]

\[
DCG@3 = 1 + 0 + 0.5
\]

\[
DCG@3 = 1.5
\]

## 7.4 Understanding IDCG

DCG alone does not tell us how close the ranking is to the best possible ranking.

We therefore calculate Ideal Discounted Cumulative Gain (IDCG).

IDCG represents the DCG of a perfect ranking, where all relevant documents appear before irrelevant documents.

Suppose:

```text
Actual ranking:
[1, 0, 1]

Ideal ranking:
[1, 1, 0]
```

Then:

\[
IDCG@3 =
\frac{1}{\log_2(2)}
+
\frac{1}{\log_2(3)}
\]

\[
IDCG@3 \approx 1.6309
\]

## 7.5 Calculating NDCG

\[
NDCG@K = \frac{DCG@K}{IDCG@K}
\]

For the example:

\[
NDCG@3 = \frac{1.5}{1.6309}
\]

\[
NDCG@3 \approx 0.9197
\]

NDCG ranges from 0 to 1.

- 1 means a perfect ranking.
- Values closer to 1 indicate better rankings.
- 0 means no relevant results were retrieved.

## 7.6 Python implementation

```python
import math


def ndcg_at_k(
    relevant: set[str],
    ranked: list[str],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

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

    # Calculate IDCG.
    ideal_relevant_count = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / idcg if idcg > 0 else 0.0
```

## 7.7 Binary versus graded relevance

Our current implementation uses binary relevance.

However, real-world retrieval evaluation can use graded relevance.

For example:

| Relevance | Meaning |
|---:|---|
| 0 | Irrelevant |
| 1 | Marginally relevant |
| 2 | Useful supporting evidence |
| 3 | Highly relevant, directly supports the answer |

For graded relevance, DCG commonly uses:

\[
DCG@K =
\sum_{i=1}^{K}
\frac{2^{rel_i}-1}{\log_2(i+1)}
\]

This gives stronger preference to highly relevant documents.

We have studied this extension conceptually, but our project implementation remains binary for now.

---

# 8. Comparing Retrieval Metrics

| Metric | Main purpose | Sensitive to ranking position? |
|---|---|---|
| Precision@K | Relevant fraction among returned slots | No |
| Recall@K | Coverage of relevant documents | No |
| RR | Position of first relevant result | Yes |
| MRR | Average first-relevant position across queries | Yes |
| NDCG@K | Quality of the entire ranking | Yes |

No single metric completely describes retrieval quality.

For our RAG project, we will monitor:

- Precision@K
- Recall@K
- MRR
- NDCG@K

We will compare multiple K values, initially K = 1, 3 and 5.

---

# 9. Building a Golden Evaluation Dataset

## 9.1 What is a golden dataset?

A golden dataset is a collection of questions with manually established ground-truth information.

For retrieval evaluation, each question should have:

- A unique question ID.
- A question.
- An answerability label.
- Relevant document IDs.
- A reference answer.
- Dataset split information.
- Useful metadata.

Our project uses JSONL format.

Each line represents one independent JSON record.

## 9.2 Our dataset structure

Example:

```json
{
  "id": "q001",
  "question": "Which paper surveys evaluation metrics and benchmarks specifically for retrieval-augmented generation?",
  "answerable": true,
  "gold_doc_ids": [
    "arxiv:2405.07437"
  ],
  "reference_answer": "Evaluation of Retrieval-Augmented Generation: A Survey reviews RAG evaluation metrics, datasets, benchmarks, and frameworks.",
  "split": "train",
  "origin": "handwritten",
  "tenant_id": "public",
  "tags": [
    "evaluation",
    "survey"
  ]
}
```

## 9.3 Our current dataset

The project currently contains 12 questions.

| Property | Count |
|---|---:|
| Total questions | 12 |
| Answerable | 10 |
| Unanswerable | 2 |
| Train questions | 8 |
| Dev questions | 4 |
| Unique gold documents | 4 |

Four unique document IDs:

```text
arxiv:2405.07437
arxiv:2408.08067
arxiv:2402.19473
arxiv:2503.10677
```

The questions cover:

- RAG evaluation.
- Claim-level diagnostics.
- RAG taxonomies.
- Knowledge-oriented RAG.
- Evaluation metrics.
- Multimodal applications.
- Benchmarking.
- Unsupported claims and missing evidence.

## 9.4 Why do we need unanswerable questions?

A production RAG system should not always produce an answer.

Consider:

> What is the exact p95 latency of the production RAG system described in these papers?

If the corpus does not provide this information, the system should not invent a number.

Unanswerable examples help us evaluate whether the system can recognize missing evidence.

However, unanswerable questions should not be included in ordinary retrieval metric averages when their gold relevance sets are empty.

We will evaluate them separately through abstention metrics in a later module.

## 9.5 Dataset splits

We use:

**Train split:** Used for development, experimentation and initial debugging.

**Dev split:** Used to validate improvements and compare retrieval configurations.

Later, we should introduce a held-out test split to estimate performance on questions that were not used during system development.

A small dataset is useful for learning and initial debugging, but it is not sufficient to establish production-level retrieval quality.

## 9.6 Relevance is not simply topical similarity

A document can discuss the same topic without providing evidence that answers the query.

For example:

Query:

> Why is reranking useful in a RAG pipeline?

Possible documents:

| Document content | Potential relevance |
|---|---:|
| Explains how cross-encoders jointly score queries and candidate passages | 3 |
| Describes a vector database's storage architecture | 0–1 |
| Explains how reranking moves useful evidence higher in the context | 3 |

A good relevance label measures answer-supporting evidence, not merely topical overlap.

For future graded evaluation, we can adopt this rubric:

| Grade | Interpretation |
|---:|---|
| 0 | Irrelevant |
| 1 | Background or marginally related |
| 2 | Useful evidence for part of the answer |
| 3 | Direct and strong supporting evidence |

---

# 10. Evaluation Runner Architecture

## 10.1 Why build an evaluation runner?

Writing metric functions is only one part of evaluation.

We need a repeatable process that can:

1. Load golden questions.
2. Load retrieval rankings.
3. Match rankings to questions.
4. Calculate metrics.
5. Aggregate scores.
6. Generate a report.

Instead of manually calculating metrics every time, we build a reusable evaluation script.

## 10.2 Architecture

```text
golden_questions.jsonl
          |
          v
     Load questions
          |
          v
    Validate records

demo_rankings.json
          |
          v
     Load rankings
          |
          v
    Validate rankings

          |
          v
    Evaluation Runner
          |
          v
    Calculate metrics
          |
          v
    Aggregate metrics
          |
          v
 evaluation_report.json
```

## 10.3 Input rankings

Before building the real retriever, we use deterministic sample rankings.

Example:

```json
{
  "q001": [
    "arxiv:2405.07437",
    "arxiv:2408.08067",
    "arxiv:2402.19473"
  ],
  "q002": [
    "arxiv:2405.07437",
    "arxiv:2408.08067",
    "arxiv:2503.10677"
  ]
}
```

The key is the question ID.

The value is the ordered list of retrieved document IDs.

These are artificial rankings used to test the evaluation infrastructure. They are not evidence of actual retrieval performance.

## 10.4 Per-query evaluation

Our `evaluate_query()` function aggregates the metrics for one question.

Example:

```python
result = evaluate_query(
    relevant={"A", "B"},
    ranked=["X", "A", "B"],
    k_values=(1, 3, 5),
)
```

It returns a dictionary with keys such as:

```text
precision@1
recall@1
ndcg@1

precision@3
recall@3
ndcg@3

precision@5
recall@5
ndcg@5

mrr
```

## 10.5 Macro-averaging

After calculating metrics for each question, we calculate their arithmetic mean.

For a metric M:

\[
MacroAverage(M) =
\frac{1}{N}\sum_{i=1}^{N}M_i
\]

Every query receives equal weight.

This makes it possible to compare retrieval systems over the same evaluation dataset.

## 10.6 Reproducibility

An evaluation report should record:

- Evaluation timestamp.
- Dataset split.
- Number of evaluated questions.
- K values.
- Input dataset hash.
- Input rankings hash.
- Per-query metrics.
- Aggregate metrics.

We use SHA256 hashes to identify the exact input files used to produce a report.

This helps us detect when results came from different evaluation inputs.

## 10.7 Running the evaluation

Example command:

```bash
python scripts/run_evaluation.py \
    --rankings evals/demo_rankings.json \
    --split all
```

For development questions only:

```bash
python scripts/run_evaluation.py \
    --rankings evals/demo_rankings.json \
    --split dev
```

The report is written to:

```text
evals/reports/evaluation_report.json
```

---

# 11. Software Testing

## 11.1 Why test metric implementations?

Metrics are foundational to the engineering decisions we will make later.

If a metric is implemented incorrectly, we may conclude that one retrieval strategy is better than another when the opposite is true.

Therefore, metric functions need unit tests.

## 11.2 Important test cases

| Test | Expected behavior |
|---|---|
| Perfect precision | 1.0 |
| No relevant results | 0.0 |
| Fewer results than K | Precision denominator remains K |
| Empty relevance set | Recall and NDCG return 0 |
| Invalid K | Raise ValueError |
| First relevant document at rank 2 | RR = 0.5 |
| No relevant result | RR = 0 |
| Empty MRR collection | MRR = 0 |
| Mismatched MRR inputs | Raise ValueError |
| Perfect ranking | NDCG = 1 |
| Imperfect ranking | NDCG less than 1 |

## 11.3 Duplicate document handling

We established a project-level invariant:

**A ranked result list should contain unique document IDs.**

For recall, we use set intersection to prevent duplicates from inflating the score.

For precision, results are counted as ranked slots. However, our evaluation runner rejects duplicate IDs in the ranking input.

For NDCG, duplicate relevant IDs should not receive repeated gain. Enforcing unique retrieval results prevents this problem.

## 11.4 Running tests

```bash
pytest -v
```

The core metric tests passed during our implementation.

The evaluation runner should also have its own tests for:

- Report generation.
- Split filtering.
- Excluding unanswerable questions.
- Missing rankings.
- Invalid JSON records.
- Duplicate IDs.
- Metric aggregation.

---

# 12. Engineering Decisions

The following decisions define our current Module 1 implementation.

| Decision | Current choice | Reason |
|---|---|---|
| Metric dependencies | Python standard library | Keep core metrics lightweight |
| Relevance representation | Binary | Start with a simple, auditable contract |
| Ranking cutoff | K = 1, 3, 5 | Compare different retrieval depths |
| Aggregation | Macro-average | Equal weight per query |
| Unanswerable queries | Separate evaluation | Avoid misleading retrieval averages |
| Duplicate retrieval IDs | Rejected by runner | Preserve ranking integrity |
| Evaluation input | JSONL + JSON | Simple and reproducible |
| Report format | JSON | Easy to inspect and consume programmatically |
| Sample rankings | Deterministic fixtures | Test without requiring a retriever |

## Important limitations

Our current dataset is small and its labels have not all been independently verified against the full-text papers.

In particular, detailed claims such as q009 and q010 need source-level verification.

Passing unit tests does not establish that the gold labels are correct.

Also, our artificial rankings cannot establish actual RAG retrieval performance.

These limitations must remain visible in our project documentation.

---

# 13. Module 1 Completion Checklist

## Metric implementation

- [x] Precision@K
- [x] Recall@K
- [x] Reciprocal Rank
- [x] Mean Reciprocal Rank
- [x] Binary NDCG@K
- [x] Per-query metric aggregation
- [x] Core metric unit tests passing

## Evaluation infrastructure

- [x] Golden question schema established
- [x] Answerable and unanswerable questions identified
- [x] Dataset splits identified
- [x] Evaluation runner designed and implemented
- [x] Deterministic sample rankings prepared
- [x] Evaluation runner tests executed and verified (20/20 tests passing via `./venv/bin/pytest -v`)
- [ ] Full-text relevance-label audit completed
- [ ] Final Module 1 Git commit

---

# 14. Debugging & Python Packaging Lessons (Session Deep Dive)

While building and running the Module 1 test suite, we hit a few classic Python bugs and packaging gotchas. Understanding **why** each one happened makes you much faster at debugging real-world Python projects.

## 14.1 Type Hints Are NOT Runtime Defaults (`reciprocal_rank`)

### What failed

`test_reciprocal_rank` called `reciprocal_rank` with only two arguments:

```python
reciprocal_rank({"b"}, ["a", "b", "c"])
```

And Python raised:

```text
TypeError: reciprocal_rank() missing 1 required positional argument: 'k'
```

### The trap: `k: int | None` vs. `k: int | None = None`

When fixing that error, a very common mistake is changing the signature to:

```python
# Still REQUIRED at runtime!
def reciprocal_rank(
    relevant: set[str],
    ranked: list[str],
    k: int | None,
) -> float:
    if k <= 0:  # Also crashes with TypeError when k is None!
        return 0.0
```

Why does this still fail?

Under the hood, Python separates **type annotations** from **runtime parameter binding**:

- `: int | None` is stored only in `func.__annotations__`. Python's interpreter does **not** enforce it or infer a default value from it. It only tells static type checkers (like mypy/Pyright) and human readers: *"the caller is allowed to pass `None` here."*
- `= None` is stored in `func.__defaults__`. That is what actually tells Python: *"if the caller omits `k`, bind `k` to `None`."*

### Step-by-step execution trace

```python
def reciprocal_rank(
    relevant: set[str],
    ranked: list[str],
    k: int | None = None,
) -> float:
    if k is not None:
        _validate_k(k)
        ranked = ranked[:k]

    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1.0 / rank

    return 0.0
```

1. **Caller omits `k`:** Python sees `k` has default `None` in `__defaults__`, so `k = None`.
2. **`if k is not None:`** skips validation and slicing, avoiding `None <= 0` (which raises `TypeError: '<=' not supported between instances of 'NoneType' and 'int'` in Python 3).
3. **Caller passes `k=3`:** `k is not None` is `True`, so `_validate_k(3)` runs and `ranked` is sliced to `ranked[:3]`.
4. **Caller passes `k=0` or `k=-1`:** `_validate_k(k)` raises `ValueError("k must be a positive integer")`.
5. **Bonus Python detail:** `ranked[:None]` is also valid Python — a slice stop of `None` means "all the way to the end," returning a shallow copy of the whole list. Doing `if k is not None:` explicitly is usually clearer to read.
6. **Subtle bug `_validate_k` prevents:** In Python, `bool` is a subclass of `int` (`isinstance(True, int)` is `True`!). Checking `isinstance(k, bool)` first ensures someone cannot accidentally pass `k=True` as `k=1` or `k=False` as `k=0`.

---

## 14.2 Failing Loudly vs. Returning Defaults (`precision_at_k`)

### What failed

`test_precision_rejects_nonpositive_k` expected `precision_at_k({"a"}, ["a"], 0)` to raise `ValueError`, but the initial implementation returned `0.0`:

```python
# Initial version — silently hides caller mistakes
if k <= 0:
    return 0.0
```

### Why this distinction matters in engineering

| Input condition | Example | Right behavior | Why |
|---|---|---|---|
| **Valid empty input** | `relevant = set()` in `recall_at_k` / `ndcg_at_k` | Return `0.0` | There is no division target; the query simply has no relevant docs. |
| **Invalid argument / contract violation** | `k = 0`, `k = -1`, `k = False` | Raise `ValueError` | Asking for "top 0" or "top -5" is a programming bug. Silently returning `0.0` makes a broken retriever look indistinguishable from a retriever that found nothing. |

**Side note — clean imports:** Early drafts of `src/rag_eval/metrics.py` also had top-level `print(...)` calls for manual testing. In Python, *every* top-level statement in a module executes the first time that module is imported (including when `pytest` imports it). Always put ad-hoc script code inside:

```python
if __name__ == "__main__":
    # Only runs when executed directly, never on import
    ...
```

---

## 14.3 How Python & `pytest` Resolve Imports (`ModuleNotFoundError: No module named 'scripts'`)

### What failed

When we added [tests/test_evaluation_runner.py](tests/test_evaluation_runner.py), line 5 had:

```python
from scripts.run_evaluation import run_evaluation
```

Running `./venv/bin/pytest -v` crashed during test collection with:

```text
ModuleNotFoundError: No module named 'scripts'
```

Yet running `./venv/bin/python -m pytest -v` **passed all 20 tests**!

### Why does that happen? (How `sys.path` works)

When Python sees `from scripts.run_evaluation import run_evaluation`, it searches the directories listed in `sys.path` in order.

Look at our project layout:

```text
rag-engineering-project/        <-- project root (.)
├── pyproject.toml              <-- pythonpath config lives here
├── scripts/
│   └── run_evaluation.py       <-- lives under project root (.)
├── src/
│   └── rag_eval/
│       └── metrics.py          <-- lives under src/
└── tests/
    └── test_evaluation_runner.py
```

Before our fix, `pyproject.toml` had:

```toml
[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

So the two commands built **different** `sys.path` lists:

```mermaid
flowchart TD
    A["import scripts.run_evaluation"] --> B{"How was pytest launched?"}
    B -->|"pytest (direct CLI)"| C["sys.path includes src/ only (no project root '.')"]
    C --> D["ModuleNotFoundError: No module named 'scripts'"]
    B -->|"python -m pytest"| E["Python adds cwd ('.') to sys.path automatically"]
    E --> F["Finds ./scripts/run_evaluation.py (PEP 420 namespace package)"]
    B -->|"pytest with pythonpath = ['.', 'src']"| G["pytest adds both '.' and 'src' to sys.path"]
    G --> H["Finds both scripts/ and src/rag_eval/"]
```

### Namespace packages vs. regular packages

Notice `scripts/` has no `__init__.py` file:

- **Regular package:** has an `__init__.py`. Every Python tool and IDE immediately recognizes it as importable.
- **Namespace package (PEP 420, Python 3.3+):** has **no** `__init__.py`. Python 3 *can* still import it as long as its parent directory (`.`) is on `sys.path` — though some editors/type checkers (like Pylance/Pyright) may still show a warning unless `__init__.py` is added or the project root is configured as an extra search path.

### Comparing the three ways to fix this

| Approach | How | Pros | Cons |
|---|---|---|---|
| **1. Update `pyproject.toml`** *(what we did)* | `pythonpath = [".", "src"]` | One-line fix; plain `pytest` works immediately. | Tests still import from `scripts/`, which is normally for CLI entry points. |
| **2. Run via `python -m pytest`** | `./venv/bin/python -m pytest -v` | No config change needed; good habit in general. | Easy to forget and run plain `pytest`. |
| **3. Move reusable logic into `src/`** | Put runner logic in `src/rag_eval/runner.py`; keep `scripts/run_evaluation.py` as a thin CLI wrapper. | Cleanest production layout; no `scripts` imports in tests. | Slightly more refactoring upfront. |

---

## 14.4 Verification Snapshot (2026-12-19)

After updating `pyproject.toml` to `pythonpath = [".", "src"]` and running:

```bash
./venv/bin/pytest -v
```

Result:

- **20 passed in 0.06s**
  - `tests/test_evaluation_runner.py`: 4 passed (report generation, unanswerable exclusion, split filtering, missing rankings detection)
  - `tests/test_metrics.py`: 16 passed (recall, precision, fewer results than k, duplicate doc handling, reciprocal rank, MRR, NDCG, empty relevance, non-positive `k` parametrized across `[0, -1, -5]`, `evaluate_query`)

## 14.5 Summary & Key Takeaways

1. **Type hints are documentation, not defaults:** `k: int | None` still requires an argument at runtime — add `= None` to make it optional, and guard `None` before comparisons like `k <= 0`.
2. **Validate aggressively, fail loudly:** Use exceptions (`ValueError`) for invalid inputs (`k <= 0`, `bool` passed as `int`), and reserve `0.0` for valid empty sets.
3. **Keep imports side-effect free:** Wrap manual test `print()` statements in `if __name__ == "__main__":`.
4. **Know what is on `sys.path`:** `ModuleNotFoundError` is usually a `sys.path` mismatch, not a missing file. Configure `[tool.pytest.ini_options].pythonpath` (or run `python -m pytest`) so pytest sees every import root.
5. **Prefer `src/` for reusable code:** Long term, keep `scripts/` as thin CLI wrappers and move core logic into `src/` so tests only import from the installable package.

---

# 15. What Comes Next — Module 2: Naive RAG Baseline

Now that we have a measurement foundation, we can build the actual RAG system.

The first objective is to implement a simple, working end-to-end RAG pipeline.

The initial architecture will be:

```text
Research Paper PDFs
        |
        v
    PDF Loading
        |
        v
   Text Extraction
        |
        v
      Chunking
        |
        v
    Embeddings
        |
        v
    Vector Index
        |
        v
   Top-K Retrieval
        |
        v
  Context Construction
        |
        v
       LLM
        |
        v
  Grounded Answer
        |
        v
     Citations
```

## Planned implementation sequence

1. Understand the complete RAG architecture.
2. Learn how PDFs are represented and processed.
3. Implement text extraction.
4. Understand document chunking and its trade-offs.
5. Generate embeddings and understand their mathematical properties.
6. Build a vector index.
7. Implement similarity-based retrieval.
8. Construct prompts using retrieved context.
9. Generate grounded answers.
10. Implement basic citation handling.
11. Connect the baseline retriever to our evaluation runner.

## Our engineering principle

We will not introduce complex retrieval techniques just because they exist.

We will first build a simple baseline, measure its performance, identify its weaknesses, and then introduce improvements supported by evidence.

For example, hybrid retrieval, reranking, query rewriting and GraphRAG should be introduced only when we have a clear reason to believe they solve a measured problem.

---

# 16. Final Takeaways

Module 1 established the foundation for evaluating our RAG system.

The most important lessons are:

1. Retrieval quality cannot be measured with a single metric.
2. Precision measures the quality of returned results.
3. Recall measures coverage of relevant documents.
4. MRR measures how early the first relevant document appears.
5. NDCG measures the quality of the entire ranking.
6. A golden dataset provides ground truth for evaluation.
7. Unanswerable queries require separate abstention evaluation.
8. Evaluation results must be reproducible.
9. Unit tests protect the correctness of our metrics.
10. Every retrieval improvement should be supported by measured results.

**The central principle of this project:**

> Build a system, measure its behavior, identify its weaknesses, and improve it based on evidence—not assumptions.

**End of Module 1 — Evaluation Foundation.**


![alt text](image.png)




## Module 2.3 — Document Chunking

### Implementation
- Implemented paragraph-aware chunking.
- Added sentence-level splitting for oversized paragraphs.
- Added word-level and character-level fallback splitting.
- Implemented configurable overlap.
- Added ChunkRecord with document and page metadata.
- Added unit tests covering chunk boundaries, overlap,
  oversized paragraphs, and metadata preservation.

### Initial experiment
Document: arxiv:2405.07437
Pages: 21
Chunks: 51
Average chunk length: 1302.29 characters
Minimum chunk length: 10 characters
Maximum chunk length: 1997 characters

### Observations
- A standalone References heading was generated.
- Bibliography entries can span multiple chunks.
- PDF extraction contains line-break hyphenation.
- Page headers may appear inside extracted content.
- Current chunking is page-independent.

### Deferred improvements
- Repeated header/footer detection.
- Hyphenation correction.
- Section-aware metadata.
- Bibliography-aware chunking.
- Cross-page chunking.

### Engineering decision
Keep the current implementation as the Naive RAG
baseline. Revisit ingestion improvements when
evaluation results demonstrate a need.

