# Research Intelligence RAG — Evaluation First

An evaluation-first RAG engineering project. Module 1 builds and audits the evaluation dataset and metric layer **before** any retrieval or generation pipeline.

## Current status

- Seed corpus: 4 arXiv paper metadata + abstract records.
- Golden set: 12 question records (8 handwritten, 4 synthetic; 2 unanswerable).
- Implemented: dependency-free Recall@k, Precision@k, MRR, binary NDCG@k, schema validator, unit tests.
- Not implemented: retriever, embeddings, vector DB, generator, LLM judge.
- Full PDFs: not downloaded in the hosted setup environment; network DNS was unavailable. Download on your machine using the script below.

## Setup (Ubuntu)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
python scripts/validate_seed.py
pytest -q
```

## Download the arXiv seed PDFs

```bash
python scripts/fetch_arxiv_pdfs.py
```

The downloader reads the paper IDs from `data/corpus/papers.json`, checks the PDF signature and minimum size, and waits between downloads. Review arXiv API terms and usage guidance before expanding the corpus.

## API credentials

```bash
cp .env.example .env
```

Add your OpenAI API key only to `.env`. Never commit it. Module 1's deterministic retrieval metrics do not require an API key. LLM-as-judge experiments will be opt-in and capped by `config.yaml`.

## Repository layout

```text
.
├── config.yaml
├── data/
│   ├── corpus/papers.json
│   └── raw_pdfs/
├── evals/golden_questions.jsonl
├── src/rag_eval/metrics.py
├── tests/test_metrics.py
├── scripts/
│   ├── fetch_arxiv_pdfs.py
│   └── validate_seed.py
└── LEARNING_LOG.md
```

## Scope discipline

Do not build ingestion, chunking, retrieval, embeddings, generation, reranking, or agents during Module 1. First improve the golden set, define label policy, implement metrics, and calibrate any judge against human labels.
