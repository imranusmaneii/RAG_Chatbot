"""
Recursive chunking module.

Splits text using RecursiveCharacterTextSplitter with hierarchical separators
that respect natural text boundaries.
"""

from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter


class RecursiveChunker:
    """Splits text using recursive character-based boundaries."""

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 100) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, text: str) -> List[str]:
        """Split text using recursive separators."""
        return self.splitter.split_text(text)

    def get_stats(self) -> dict:
        """Return chunking configuration stats."""
        return {
            "method": "Recursive",
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "separators": ["\\n\\n", "\\n", ". ", " ", ""],
        }
