"""
Dense retrieval module.

Uses TF-IDF embeddings with FAISS for vector-based similarity search.
Falls back to sklearn when sentence-transformers/torch is unavailable.
"""

import os
import time
import pickle
from typing import List, Tuple

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class DenseRetriever:
    """Dense vector retrieval using TF-IDF + FAISS."""

    EMBEDDING_MODEL = "TF-IDF (sklearn)"

    def __init__(self, persist_dir: str) -> None:
        self.persist_dir = persist_dir
        self.vectorizer: TfidfVectorizer | None = None
        self.index: faiss.IndexFlatL2 | None = None
        self.chunks: List[str] = []
        self.chunk_ids: List[int] = []
        self._dimension: int = 0

    def _encode(self, texts: List[str], fit: bool = False) -> np.ndarray:
        """Encode texts into TF-IDF vectors, L2-normalized for cosine similarity."""
        from sklearn.preprocessing import normalize as sk_normalize

        if fit or self.vectorizer is None:
            self.vectorizer = TfidfVectorizer(
                stop_words="english",
                max_features=8192,
                sublinear_tf=True,
                ngram_range=(1, 2),
                analyzer="word",
            )
            matrix = self.vectorizer.fit_transform(texts)
        else:
            matrix = self.vectorizer.transform(texts)
        arr = np.array(matrix.toarray(), dtype=np.float32)
        return sk_normalize(arr, norm="l2")

    def build_index(self, chunks: List[str]) -> None:
        """Build FAISS index from chunks using inner product (cosine via normalized vectors)."""
        self.chunks = chunks
        self.chunk_ids = list(range(len(chunks)))

        embeddings = self._encode(chunks, fit=True)
        self._dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self._dimension)
        self.index.add(embeddings)

        os.makedirs(self.persist_dir, exist_ok=True)
        faiss.write_index(self.index, os.path.join(self.persist_dir, "index.faiss"))
        with open(os.path.join(self.persist_dir, "chunks.pkl"), "wb") as f:
            pickle.dump(
                {
                    "chunks": self.chunks,
                    "ids": self.chunk_ids,
                    "vectorizer": self.vectorizer,
                    "dimension": self._dimension,
                },
                f,
            )

    def load_index(self) -> bool:
        """Load existing FAISS index from disk. Returns True if successful."""
        index_path = os.path.join(self.persist_dir, "index.faiss")
        chunks_path = os.path.join(self.persist_dir, "chunks.pkl")

        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            return False

        self.index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            data = pickle.load(f)
            self.chunks = data["chunks"]
            self.chunk_ids = data["ids"]
            self.vectorizer = data.get("vectorizer")
            self._dimension = data.get("dimension", 0)
        return True

    def retrieve(self, query: str, k: int = 3) -> Tuple[List[str], List[float], List[int], float]:
        """
        Retrieve top-k chunks by dense similarity with keyword pre-boost.

        Returns:
            (chunks, scores, chunk_ids, time_taken)
        """
        if self.index is None:
            raise RuntimeError("Index not built or loaded.")

        start = time.time()
        query_embedding = self._encode([query])
        # Retrieve more candidates, then re-rank with keyword boost
        n_candidates = min(k * 4, len(self.chunks))
        distances, indices = self.index.search(query_embedding, n_candidates)
        elapsed = time.time() - start

        # Keyword pre-boost: find chunks containing query keywords
        query_words = set(query.lower().split())
        stop = {"is", "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
                "it", "its", "does", "do", "what", "how", "when", "who", "where", "why",
                "can", "will", "this", "that", "with", "from", "by", "as", "are", "was",
                "were", "be", "been", "being", "have", "has", "had", "not", "no", "but",
                "if", "so", "than", "too", "very", "just", "about", "also"}
        query_words = query_words - stop

        candidates = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):
                cosine_sim = float(dist)
                chunk_lower = self.chunks[idx].lower()
                # Count keyword matches
                kw_bonus = sum(0.15 for w in query_words if w in chunk_lower)
                final_score = cosine_sim + kw_bonus
                candidates.append((self.chunks[idx], final_score, int(idx)))

        # Sort by boosted score and take top-k
        candidates.sort(key=lambda x: x[1], reverse=True)
        results = candidates[:k]

        retrieved_chunks = [c[0] for c in results]
        retrieved_scores = [c[1] for c in results]
        retrieved_ids = [c[2] for c in results]

        return retrieved_chunks, retrieved_scores, retrieved_ids, elapsed

    def get_stats(self) -> dict:
        """Return retrieval configuration stats."""
        return {
            "method": "Dense (FAISS + TF-IDF)",
            "embedding_model": self.EMBEDDING_MODEL,
            "index_size": len(self.chunks),
            "dimension": self._dimension,
        }
