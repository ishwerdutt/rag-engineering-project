
import pytest

from rag_ingestion.chunker import (
    chunk_text,
    chunk_document,
)
from rag_ingestion.models import (
    DocumentRecord,
    PageRecord,
)


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []


def test_single_short_paragraph():
    text = "Retrieval augmented generation combines retrieval and generation."

    chunks = chunk_text(
        text,
        max_chars=100,
        overlap_chars=10,
    )

    assert len(chunks) == 1
    assert chunks[0] == text


def test_paragraphs_are_combined():
    text = (
        "First paragraph.\n\n"
        "Second paragraph.\n\n"
        "Third paragraph."
    )

    chunks = chunk_text(
        text,
        max_chars=100,
        overlap_chars=10,
    )

    assert len(chunks) == 1
    assert "First paragraph." in chunks[0]
    assert "Second paragraph." in chunks[0]
    assert "Third paragraph." in chunks[0]


def test_chunk_size_is_respected():
    text = (
        "A" * 40 + "\n\n"
        + "B" * 40 + "\n\n"
        + "C" * 40
    )

    chunks = chunk_text(
        text,
        max_chars=50,
        overlap_chars=10,
    )

    assert len(chunks) > 1
    assert all(len(chunk) <= 50 for chunk in chunks)


def test_oversized_paragraph_is_split():
    text = "This is a sentence. " * 30

    chunks = chunk_text(
        text,
        max_chars=80,
        overlap_chars=10,
    )

    assert len(chunks) > 1
    assert all(len(chunk) <= 80 for chunk in chunks)


def test_overlap_reuses_complete_text_units():
    text = (
        "First paragraph.\n\n"
        "Second paragraph.\n\n"
        "Third paragraph."
    )

    chunks = chunk_text(
        text,
        max_chars=35,
        overlap_chars=20,
    )

    assert len(chunks) >= 2

    # The second paragraph should be shared
    # between the first two chunks.
    assert "Second paragraph." in chunks[0]
    assert "Second paragraph." in chunks[1]


def test_invalid_chunk_configuration():
    with pytest.raises(ValueError):
        chunk_text("Some text", max_chars=0)

    with pytest.raises(ValueError):
        chunk_text(
            "Some text",
            max_chars=100,
            overlap_chars=100,
        )

    with pytest.raises(ValueError):
        chunk_text(
            "Some text",
            max_chars=100,
            overlap_chars=-1,
        )


def test_chunk_document_preserves_metadata():
    document = DocumentRecord(
        document_id="arxiv:2405.07437",
        filename="2405.07437.pdf",
        total_pages=2,
        total_characters=65,
        pages=[
            PageRecord(
                page_number=1,
                text="First page content.",
                character_count=20,
                is_empty=False,
            ),
            PageRecord(
                page_number=2,
                text="Second page content.",
                character_count=21,
                is_empty=False,
            ),
        ],
        metadata={"sha256": "abc123"},
    )

    chunks = chunk_document(
        document,
        max_chars=100,
        overlap_chars=10,
    )

    assert len(chunks) == 2

    assert chunks[0].document_id == "arxiv:2405.07437"
    assert chunks[0].page_start == 1
    assert chunks[1].page_start == 2

    assert chunks[0].metadata["source"] == "2405.07437.pdf"
    assert chunks[0].metadata["sha256"] == "abc123"


def test_empty_pages_are_skipped():
    document = DocumentRecord(
        document_id="test-paper",
        filename="test.pdf",
        total_pages=2,
        total_characters=10,
        pages=[
            PageRecord(
                page_number=1,
                text="",
                character_count=0,
                is_empty=True,
            ),
            PageRecord(
                page_number=2,
                text="Useful content.",
                character_count=15,
                is_empty=False,
            ),
        ],
    )

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].page_start == 2
