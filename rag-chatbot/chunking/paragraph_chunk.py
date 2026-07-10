"""
Paragraph chunking module.

Splits text on blank lines so each paragraph becomes one chunk.
"""

from typing import List


class ParagraphChunker:
    """Splits text into paragraph-based chunks."""

    def __init__(self) -> None:
        pass

    def chunk(self, text: str) -> List[str]:
        """Split text on blank lines; merge small paragraphs (< 100 chars) with the next."""
        paragraphs = text.split("\n\n")
        raw = [p.strip() for p in paragraphs if p.strip()]

        merged = []
        buffer = ""
        for p in raw:
            buffer = (buffer + "\n\n" + p).strip() if buffer else p
            if len(buffer) >= 100:
                merged.append(buffer)
                buffer = ""
        if buffer:
            # Append leftover to the last chunk, or keep as-is
            if merged:
                merged[-1] = merged[-1] + "\n\n" + buffer
            else:
                merged.append(buffer)

        return merged

    def get_stats(self) -> dict:
        """Return chunking configuration stats."""
        return {
            "method": "Paragraph",
            "split_by": "blank lines",
        }
