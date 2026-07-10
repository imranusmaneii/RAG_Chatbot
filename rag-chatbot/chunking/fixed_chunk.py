"""
Fixed-size chunking module.

Splits text into fixed-size chunks using RecursiveCharacterTextSplitter
configured with uniform chunk sizes.
"""

from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter


class FixedChunker:
    """Splits text into fixed-size chunks with overlap."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[""],
        )

    def chunk(self, text: str) -> List[str]:
        """Split text into fixed-size chunks."""
        return self.splitter.split_text(text)

    def get_stats(self) -> dict:
        """Return chunking configuration stats."""
        return {
            "method": "Fixed Size",
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }
