"""Download the small arXiv seed corpus. Run locally where outbound HTTPS is allowed.

The arXiv API documentation asks clients to use the API politely. This script downloads
at most one PDF at a time and waits between requests. It does not scrape HTML pages.
"""
from __future__ import annotations
import json, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "data/corpus/papers.json"
OUT = ROOT / "data/raw_pdfs"
OUT.mkdir(parents=True, exist_ok=True)

papers = json.loads(PAPERS.read_text())
for paper in papers:
    target = OUT / f"{paper['arxiv_id']}.pdf"
    if target.exists() and target.stat().st_size > 10_000:
        print(f"SKIP {paper['arxiv_id']}: already downloaded ({target.stat().st_size} bytes)")
        continue
    request = urllib.request.Request(
        paper["pdf_url"],
        headers={"User-Agent": "research-intelligence-rag-learning-project/0.1 (educational use)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        if not data.startswith(b"%PDF") or len(data) < 10_000:
            raise ValueError("response does not look like a valid PDF")
        target.write_bytes(data)
        print(f"OK {paper['arxiv_id']}: {len(data)} bytes")
    except Exception as exc:
        print(f"FAIL {paper['arxiv_id']}: {exc}")
    time.sleep(3)
