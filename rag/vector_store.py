"""Step 4 - Store: keep all chunk vectors so we can search them quickly.

Why does this step exist?
    Embedding is the slow, expensive part. We do it ONCE when documents are
    added ("ingest"), save the result, and every question afterwards only needs
    to embed the short question and compare.

This is a tiny "vector database" built on NumPy:
    Good:  zero setup, easy to read, exact results.
    Weak:  compares the question with EVERY chunk (brute force) and keeps
           everything in memory. Fine for thousands of chunks, slow for millions.
    Next:  FAISS / Chroma / pgvector / Vertex AI Vector Search, which use
           approximate nearest-neighbour indexes (HNSW, IVF) to stay fast at scale.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunker import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity: 1.0 = same direction, 0 = unrelated


class VectorStore:
    def __init__(self, vectors: np.ndarray, chunks: list[Chunk], embedder_kind: str, embedder_blob: bytes):
        if len(vectors) != len(chunks):
            raise ValueError("Every chunk needs exactly one vector")
        self.vectors = vectors
        self.chunks = chunks
        self.embedder_kind = embedder_kind
        self.embedder_blob = embedder_blob

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        """Return the top_k chunks most similar to the query.

        Vectors are normalised, so `vectors @ query` gives the cosine similarity
        of the query with every chunk in a single operation.
        """
        scores = self.vectors @ query_vector
        top_k = min(top_k, len(scores))
        # argpartition finds the best k without sorting everything: O(n) not O(n log n).
        best = np.argpartition(-scores, top_k - 1)[:top_k]
        best = best[np.argsort(-scores[best])]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in best]

    # ---- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = [{"text": c.text, "source": c.source, "chunk_id": c.chunk_id} for c in self.chunks]
        np.savez_compressed(
            p,
            vectors=self.vectors,
            meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
            embedder_kind=np.array(self.embedder_kind),
            embedder_blob=np.frombuffer(self.embedder_blob, dtype=np.uint8),
        )

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        if not Path(path).exists():
            raise FileNotFoundError(f"No index at {path}. Run:  python app.py ingest")
        data = np.load(path, allow_pickle=False)
        meta = json.loads(data["meta"].tobytes().decode())
        chunks = [Chunk(**m) for m in meta]
        return cls(data["vectors"], chunks, str(data["embedder_kind"]), data["embedder_blob"].tobytes())
