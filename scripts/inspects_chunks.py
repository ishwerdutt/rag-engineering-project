import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_ingestion.pdf_loader import load_pdf
from rag_ingestion.chunker import chunk_document


pdf_path = PROJECT_ROOT / "data/raw_pdfs/2405.07437.pdf"

document = load_pdf(
    pdf_path,
    document_id="arxiv:2405.07437",
)

chunks = chunk_document(
    document,
    max_chars=2000,
    overlap_chars=200,
)

print(f"Document: {document.document_id}")
print(f"Pages: {document.total_pages}")
print(f"Total chunks: {len(chunks)}")

lengths = [len(chunk.text) for chunk in chunks]

if lengths:
    print(f"Average chunk length: {sum(lengths) / len(lengths):.2f}")
    print(f"Minimum chunk length: {min(lengths)}")
    print(f"Maximum chunk length: {max(lengths)}")

for chunk in chunks[:5]:
    print("\n" + "=" * 80)
    print(f"Chunk ID: {chunk.chunk_id}")
    print(f"Page: {chunk.page_start}")
    print(f"Characters: {len(chunk.text)}")
    print(chunk.text[:1000])
    
    
print("\nSmallest chunks:")

for chunk in sorted(chunks, key=lambda c: len(c.text))[:10]:
    print("\n" + "-" * 60)
    print("ID:", chunk.chunk_id)
    print("Page:", chunk.page_start)
    print("Length:", len(chunk.text))
    print("Content:", repr(chunk.text))
    
    
print("\nAll chunks sorted by length:")

for chunk in sorted(chunks, key=lambda c: len(c.text))[:10]:
    print("\n" + "=" * 70)
    print("ID:", chunk.chunk_id)
    print("Page:", chunk.page_start)
    print("Length:", len(chunk.text))
    print("Content:", repr(chunk.text))
    
    
for chunk in chunks:
    if chunk.page_start == 14:
        print("\n" + "=" * 70)
        print("ID:", chunk.chunk_id)
        print("Length:", len(chunk.text))
        print(chunk.text)