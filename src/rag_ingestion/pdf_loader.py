"""open pdfs and extracts the text from them"""
from __future__ import annotations
import hashlib
from pathlib import Path
import pymupdf as fitz

from rag_ingestion.models import (
    DocumentRecord,
    PageRecord,
)

from rag_ingestion.text_cleaner import normalize_text

def calculate_sha256(file_path: Path) -> str:
    """calculate the SHA256 hash of a file"""
    
    digest = hashlib.sha256()
    
    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)
    
    return digest.hexdigest()


def load_pdf(file_path: Path, document_id: str | None = None) -> DocumentRecord:
    """Extract text and metadata from a pdf
    
    Returns a structured document record"""
    
    
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")
    
    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"File is not a PDF: {file_path}")
    
    if document_id is None:
        document_id = file_path.stem
        
        
    pages: list[PageRecord] = []
    
    try:
        with fitz.open(file_path) as pdf:
            
            metadata = {
                key: value
                for key, value in pdf.metadata.items()
                if value
            }
            
            total_pages = len(pdf)
            
            for page_idx in range(total_pages):
                page = pdf[page_idx]
                
                # Extract text from the page
                extracted_text = page.get_text(
                    "text",
                    sort = True,
                )
                
                cleaned_text = normalize_text(extracted_text)
                
                page_record = PageRecord(
                    page_number = page_idx + 1,
                    text = cleaned_text,
                    character_count = len(cleaned_text),
                    is_empty = len(cleaned_text) == 0,
                )
                pages.append(page_record)
                
                
    except Exception as e:
        raise RuntimeError(f"Failed to load PDF {file_path.name}: {e}") from e
    
    total_characters = sum(page.character_count for page in pages)
    metadata["sha256"] = calculate_sha256(file_path)
    
    return DocumentRecord(
        document_id = document_id,
        filename = file_path.name,
        total_pages = len(pages),
        total_characters = total_characters,
        pages = pages,
        metadata = metadata,
    )


