"""
Document loader utility.

Handles loading the knowledge base document from disk.
"""

import os
import re
from typing import Optional


def load_document(file_path: Optional[str] = None) -> str:
    """
    Load the AI Season knowledge base document.
    Cleans separator lines and extra whitespace.
    """
    if file_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_path = os.path.join(base_dir, "data", "aiseason-document.txt")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Document not found at: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Remove separator lines like =====, ----, ####
    text = re.sub(r'^[=\-#]{4,}\s*$', '', text, flags=re.MULTILINE)
    # Collapse 3+ blank lines into 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Strip leading/trailing whitespace from each line
    lines = [line.rstrip() for line in text.split('\n')]
    text = '\n'.join(lines)
    return text.strip()


def get_document_stats(text: str) -> dict:
    """Return basic statistics about the loaded document."""
    lines = text.split("\n")
    words = text.split()
    paragraphs = [p for p in text.split("\n\n") if p.strip()]

    return {
        "total_characters": len(text),
        "total_words": len(words),
        "total_lines": len(lines),
        "total_paragraphs": len(paragraphs),
    }
