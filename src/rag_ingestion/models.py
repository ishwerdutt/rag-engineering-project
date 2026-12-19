"""define doc and page models"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class PageRecord:
    """Represents one extracted page from a pdf doc"""
    
    page_number: int
    text: str
    character_count: int
    is_empty: bool
    
    
@dataclass
class DocumentRecord:
    """Represents one extracted pdf doc"""
    
    document_id: str
    filename: str
    total_pages: int
    total_characters: int
    pages: list[PageRecord]  # we have defined the pagerecord dataclass above
    
    metadata: dict = field(default_factory=dict)  # optional metadata about the document
    
    @property
    def empty_pages(self) -> List[int]:
        """Return page numbers with no extracted text"""
        
        return [
            page.page_number for page in self.pages if page.is_empty
        ]
        
    @property
    def extraction_success_rate(self) ->float:
        """Returns the pages containing extracted text"""
        
        if self.total_pages == 0:
            return 0.0
        
        successful_pages = self.total_pages - len(self.empty_pages)
        return successful_pages / self.total_pages
    
    
    
    
### classes for chunks

@dataclass 
class ChunkRecord:
    """Represents one chunk of text extracted from a pdf doc"""
    
    chunk_id:str
    document_id: str
    page_start: int
    page_end: int
    chunk_index: int
    text: str
    metadata: dict = field(default_factory=dict)  # optional metadata about the chunk
    