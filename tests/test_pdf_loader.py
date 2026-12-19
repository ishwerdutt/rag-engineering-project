
import pytest
import fitz

from rag_ingestion.pdf_loader import load_pdf, calculate_sha256
from rag_ingestion.models import PageRecord, DocumentRecord


def create_test_pdf(path, pages):
    """Create a small PDF with specified page contents."""
    doc = fitz.open()

    for text in pages:
        page = doc.new_page()

        if text:
            page.insert_text((72, 72), text)

    doc.save(path)
    doc.close()


def test_load_single_page_pdf(tmp_path):
    pdf_path = tmp_path / "test.pdf"

    create_test_pdf(
        pdf_path,
        ["Hello RAG Engineering"]
    )

    document = load_pdf(pdf_path, "test_document")

    assert document.document_id == "test_document"
    assert document.total_pages == 1
    assert "Hello RAG Engineering" in document.pages[0].text
    assert document.pages[0].page_number == 1


def test_load_multiple_page_pdf(tmp_path):
    pdf_path = tmp_path / "multiple.pdf"

    create_test_pdf(
        pdf_path,
        ["First page", "Second page", "Third page"]
    )

    document = load_pdf(pdf_path)

    assert document.total_pages == 3
    assert document.pages[0].page_number == 1
    assert document.pages[1].page_number == 2
    assert document.pages[2].page_number == 3

    assert "First page" in document.pages[0].text
    assert "Second page" in document.pages[1].text
    assert "Third page" in document.pages[2].text


def test_empty_page_detection(tmp_path):
    pdf_path = tmp_path / "empty_page.pdf"

    create_test_pdf(
        pdf_path,
        ["Some text", "", "More text"]
    )

    document = load_pdf(pdf_path)

    assert document.total_pages == 3
    assert document.empty_pages == [2]
    assert document.pages[1].is_empty is True
    assert document.extraction_success_rate == pytest.approx(2 / 3)


def test_missing_pdf():
    with pytest.raises(FileNotFoundError):
        load_pdf("missing.pdf")


def test_non_pdf_file(tmp_path):
    file_path = tmp_path / "test.txt"
    file_path.write_text("Not a PDF")

    with pytest.raises(ValueError):
        load_pdf(file_path)


def test_sha256_calculation(tmp_path):
    pdf_path = tmp_path / "test.pdf"

    create_test_pdf(pdf_path, ["Testing hash"])

    first_hash = calculate_sha256(pdf_path)
    second_hash = calculate_sha256(pdf_path)

    assert first_hash == second_hash
    assert len(first_hash) == 64


def test_zero_page_document_properties():
    document = DocumentRecord(
        document_id="empty",
        filename="empty.pdf",
        total_pages=0,
        total_characters=0,
        pages=[],
    )

    assert document.extraction_success_rate == 0.0
    assert document.empty_pages == []
