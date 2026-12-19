
from __future__ import annotations

import re

from rag_ingestion.models import DocumentRecord, ChunkRecord
from rag_ingestion.text_cleaner import normalize_text


def split_oversized_paragraph(
    paragraph: str,
    max_chars: int,
) -> list[str]:
    """
    Split a paragraph that exceeds max_chars.

    First attempts sentence-level splitting.
    If an individual sentence is too long, splits it
    at whitespace boundaries, falling back to hard splits.
    """

    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())

    pieces = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""

            words = sentence.split()
            word_chunk = ""

            for word in words:
                candidate = (
                    f"{word_chunk} {word}".strip()
                )

                if len(candidate) <= max_chars:
                    word_chunk = candidate
                else:
                    if word_chunk:
                        pieces.append(word_chunk)

                    if len(word) > max_chars:
                        # Last resort: split an exceptionally
                        # long word into smaller character blocks.
                        for start in range(
                            0, len(word), max_chars
                        ):
                            pieces.append(
                                word[start:start + max_chars]
                            )
                        word_chunk = ""
                    else:
                        word_chunk = word

            if word_chunk:
                pieces.append(word_chunk)

            continue

        candidate = f"{current} {sentence}".strip()

        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)

            current = sentence

    if current:
        pieces.append(current)

    return pieces


def split_into_paragraphs(text: str) -> list[str]:
    """Extract non-empty paragraphs from normalized text."""

    text = normalize_text(text)

    if not text:
        return []

    return [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]


def chunk_text(
    text: str,
    max_chars: int = 2000,
    overlap_chars: int = 200,
) -> list[str]:
    """
    Create paragraph-aware chunks with paragraph-level overlap.

    max_chars: maximum characters in a chunk.
    overlap_chars: approximate number of characters
                   repeated between adjacent chunks.
    """

    if not isinstance(max_chars, int) or isinstance(max_chars, bool):
        raise ValueError("max_chars must be an integer.")

    if not isinstance(overlap_chars, int) or isinstance(overlap_chars, bool):
        raise ValueError("overlap_chars must be an integer.")

    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")

    if overlap_chars < 0:
        raise ValueError("overlap_chars cannot be negative.")

    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars.")

    paragraphs = split_into_paragraphs(text)

    if not paragraphs:
        return []

    # Ensure every paragraph fits within the maximum size.
    atoms = []

    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            atoms.append(paragraph)
        else:
            atoms.extend(
                split_oversized_paragraph(
                    paragraph,
                    max_chars,
                )
            )

    chunks = []
    start = 0

    while start < len(atoms):
        current_parts = []
        current_size = 0
        end = start

        # Greedily add complete paragraphs/sentence pieces.
        while end < len(atoms):
            separator_size = 2 if current_parts else 0
            required_size = (
                separator_size + len(atoms[end])
            )

            if current_size + required_size > max_chars:
                break

            current_parts.append(atoms[end])
            current_size += required_size
            end += 1

        if end == start:
            raise RuntimeError(
                "Chunker could not make progress."
            )

        chunks.append("\n\n".join(current_parts))

        if end >= len(atoms):
            break

        # Find the largest complete-unit suffix that fits
        # approximately within the overlap budget.
        next_start = end
        overlap_size = 0

        while next_start > start + 1:
            candidate = atoms[next_start - 1]
            separator_size = 2 if overlap_size else 0
            required_size = len(candidate) + separator_size

            if overlap_size + required_size > overlap_chars:
                break

            overlap_size += required_size
            next_start -= 1

        # Always advance, even if no unit fits the overlap.
        start = next_start if next_start < end else end

    return chunks


def chunk_document(
    document: DocumentRecord,
    max_chars: int = 2000,
    overlap_chars: int = 200,
) -> list[ChunkRecord]:
    """Convert an extracted document into traceable chunks."""

    chunks: list[ChunkRecord] = []
    chunk_index = 0

    for page in document.pages:

        if page.is_empty:
            continue

        page_chunks = chunk_text(
            text=page.text,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )

        for page_chunk_index, chunk in enumerate(
            page_chunks, start=1
        ):
            chunk_index += 1

            chunk_id = (
                f"{document.document_id}"
                f"_p{page.page_number:03d}"
                f"_c{page_chunk_index:03d}"
            )

            metadata = {
                "source": document.filename,
            }

            if document.metadata.get("sha256"):
                metadata["sha256"] = (
                    document.metadata["sha256"]
                )

            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    page_start=page.page_number,
                    page_end=page.page_number,
                    chunk_index=chunk_index,
                    text=chunk,
                    metadata=metadata,
                )
            )

    return chunks
