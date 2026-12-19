
from __future__ import annotations

import argparse
import json
import sys

from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_ingestion.pdf_loader import load_pdf


def main():

    parser = argparse.ArgumentParser(
        description="Ingest research-paper PDFs."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data/raw_pdfs",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data/processed",
    )

    args = parser.parse_args()

    input_dir = args.input
    output_dir = args.output

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pdf_files = sorted(input_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {input_dir}")
        return

    report = {
        "total_files": len(pdf_files),
        "successful_files": 0,
        "failed_files": 0,
        "documents": [],
        "errors": [],
    }

    for pdf_path in pdf_files:

        print(f"\nProcessing: {pdf_path.name}")

        try:
            document_id = pdf_path.stem

            # Convert arXiv-style filenames to our corpus IDs.
            if (
                document_id.replace(".", "").isdigit()
                and document_id.count(".") == 1
            ):
                document_id = f"arxiv:{document_id}"

            document = load_pdf(
                pdf_path,
                document_id=document_id,
            )

            output_path = (
                output_dir / f"{pdf_path.stem}.json"
            )

            with output_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    asdict(document),
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

            report["successful_files"] += 1

            report["documents"].append({
                "document_id": document.document_id,
                "filename": document.filename,
                "pages": document.total_pages,
                "characters": document.total_characters,
                "empty_pages": document.empty_pages,
                "extraction_success_rate": (
                    document.extraction_success_rate
                ),
            })

            print(
                f"Pages: {document.total_pages} | "
                f"Characters: {document.total_characters} | "
                f"Empty pages: {len(document.empty_pages)}"
            )

        except Exception as exc:

            report["failed_files"] += 1

            report["errors"].append({
                "filename": pdf_path.name,
                "error": str(exc),
            })

            print(f"ERROR: {exc}")

    report_path = output_dir / "ingestion_report.json"

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n========== INGESTION SUMMARY ==========")

    print(f"Total PDFs: {report['total_files']}")
    print(f"Successful: {report['successful_files']}")
    print(f"Failed: {report['failed_files']}")

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
