"""
BM25 sparse retrieval module.

Uses rank-bm25 for keyword-based sparse retrieval.
"""

import os
import time
import pickle
from typing import List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi


class BM25Retriever:
    """Sparse retrieval using BM25 (rank-bm25)."""

    def __init__(self, persist_dir: str) -> None:
        self.persist_dir = persist_dir
        self.bm25: BM25Okapi | None = None
        self.chunks: List[str] = []
        self.chunk_ids: List[int] = []
        self.tokenized_chunks: List[List[str]] = []

    def _tokenize(self, text: str) -> List[str]:
        """Simple whitespace + lowercase tokenization."""
        return text.lower().split()

    def build_index(self, chunks: List[str]) -> None:
        """Build BM25 index from chunks."""
        self.chunks = chunks
        self.chunk_ids = list(range(len(chunks)))
        self.tokenized_chunks = [self._tokenize(c) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_chunks)

        os.makedirs(self.persist_dir, exist_ok=True)
        with open(os.path.join(self.persist_dir, "bm25.pkl"), "wb") as f:
            pickle.dump(
                {
                    "chunks": self.chunks,
                    "ids": self.chunk_ids,
                    "tokenized": self.tokenized_chunks,
                },
                f,
            )

    def load_index(self) -> bool:
        """Load existing BM25 index from disk. Returns True if successful."""
        bm25_path = os.path.join(self.persist_dir, "bm25.pkl")

        if not os.path.exists(bm25_path):
            return False

        with open(bm25_path, "rb") as f:
            data = pickle.load(f)
            self.chunks = data["chunks"]
            self.chunk_ids = data["ids"]
            self.tokenized_chunks = data["tokenized"]
            self.bm25 = BM25Okapi(self.tokenized_chunks)
        return True

    def retrieve(self, query: str, k: int = 3) -> Tuple[List[str], List[float], List[int], float]:
        """
        Retrieve top-k chunks by BM25 score with keyword pre-boost.

        Returns:
            (chunks, scores, chunk_ids, time_taken)
        """
        if self.bm25 is None:
            raise RuntimeError("Index not built or loaded.")

        start = time.time()
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Keyword pre-boost: extra weight for chunks containing more query words
        query_words = set(tokenized_query)
        stop = {"is", "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
                "it", "its", "does", "do", "what", "how", "when", "who", "where", "why",
                "can", "will", "this", "that", "with", "from", "by", "as", "are", "was",
                "were", "be", "been", "being", "have", "has", "had", "not", "no", "but"}
        query_words = query_words - stop

        boosted_scores = scores.copy()
        for i, chunk in enumerate(self.chunks):
            chunk_lower = chunk.lower()
            kw_bonus = sum(0.5 for w in query_words if w in chunk_lower)
            boosted_scores[i] += kw_bonus

        top_indices = np.argsort(boosted_scores)[::-1][:k]
        elapsed = time.time() - start

        retrieved_chunks = []
        retrieved_scores = []
        retrieved_ids = []

        for idx in top_indices:
            if idx < len(self.chunks) and boosted_scores[idx] > 0:
                retrieved_chunks.append(self.chunks[idx])
                retrieved_scores.append(float(boosted_scores[idx]))
                retrieved_ids.append(int(idx))

        return retrieved_chunks, retrieved_scores, retrieved_ids, elapsed

    def get_stats(self) -> dict:
        """Return retrieval configuration stats."""
        return {
            "method": "BM25 (Sparse)",
            "index_size": len(self.chunks),
            "tokenization": "whitespace + lowercase",
        }
