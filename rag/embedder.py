"""Step 3 - Embed: turn text into numbers (vectors) a computer can compare.

Why does this step exist?
    Computers can't compare *meaning* of words directly, but they can compare
    lists of numbers very fast. An embedding maps text to a vector so that
    similar text ends up with similar vectors. "How do I reset my password?" and
    "I forgot my login" should land close together.

Two options here, on purpose:
    TfidfEmbedder  - classic keyword statistics. Runs anywhere, no download.
                     Matches WORDS, not meaning ("car" != "vehicle").
    SbertEmbedder  - a small neural network (sentence-transformers). Matches
                     MEANING. Needs a one-time ~90 MB model download.
Start with TF-IDF to understand the pipeline, then switch with RAG_EMBEDDER=sbert
and compare the answers. That comparison is the best lesson in this repo.
"""

from __future__ import annotations

import pickle

import numpy as np


class TfidfEmbedder:
    """Keyword-based vectors. Must be `fit` on the corpus before use."""

    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        # sublinear_tf dampens very repetitive words; ngram (1,2) catches "load balancer".
        self._vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self._vec.fit(texts)
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._vec.transform(texts).toarray().astype(np.float32)
        return _normalize(vectors)

    # TF-IDF learns a vocabulary, so it must be saved with the index.
    def dumps(self) -> bytes:
        return pickle.dumps(self._vec)

    @classmethod
    def loads(cls, blob: bytes) -> "TfidfEmbedder":
        obj = cls.__new__(cls)
        obj._vec = pickle.loads(blob)
        return obj


class SbertEmbedder:
    """Neural sentence embeddings (meaning-aware)."""

    name = "sbert"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> "SbertEmbedder":
        return self  # pre-trained: nothing to learn from our corpus

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return _normalize(vectors.astype(np.float32))

    def dumps(self) -> bytes:
        return self.model_name.encode()

    @classmethod
    def loads(cls, blob: bytes) -> "SbertEmbedder":
        return cls(blob.decode())


def make_embedder(kind: str, sbert_model: str):
    if kind == "tfidf":
        return TfidfEmbedder()
    if kind == "sbert":
        return SbertEmbedder(sbert_model)
    raise ValueError(f"Unknown embedder '{kind}'. Use 'tfidf' or 'sbert'.")


def load_embedder(kind: str, blob: bytes):
    return {"tfidf": TfidfEmbedder, "sbert": SbertEmbedder}[kind].loads(blob)


def _normalize(v: np.ndarray) -> np.ndarray:
    """Scale every vector to length 1.

    Why? Then cosine similarity is just a dot product, which is one fast matrix
    multiplication for all chunks at once.
    """
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid dividing by zero for empty/unknown text
    return v / norms
