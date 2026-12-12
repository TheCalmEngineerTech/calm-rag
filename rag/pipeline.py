"""The whole RAG flow in two functions: ingest() once, ask() many times.

    INGEST:  load -> chunk -> embed -> save index
    ASK:     embed question -> retrieve top chunks -> filter -> generate answer
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunker import chunk_documents
from .config import Settings
from .embedder import load_embedder, make_embedder
from .generator import generate
from .loader import load_documents
from .vector_store import SearchResult, VectorStore


def ingest(s: Settings) -> VectorStore:
    """Build the index from the documents folder and save it."""
    docs = load_documents(s.data_dir)
    if not docs:
        raise ValueError(f"No .txt or .md files found in {s.data_dir}")
    chunks = chunk_documents(docs, s.chunk_size, s.chunk_overlap)
    texts = [c.text for c in chunks]

    embedder = make_embedder(s.embedder, s.sbert_model).fit(texts)
    vectors = embedder.embed(texts)

    store = VectorStore(vectors, chunks, embedder.name, embedder.dumps())
    store.save(s.index_path)
    print(f"Indexed {len(docs)} documents -> {len(chunks)} chunks ({embedder.name}). Saved to {s.index_path}")
    return store


@dataclass
class Answer:
    text: str
    sources: list[SearchResult]


def ask(question: str, s: Settings, store: VectorStore | None = None) -> Answer:
    """Answer one question using the saved index (Step 5 - Retrieve, then Step 6)."""
    store = store or VectorStore.load(s.index_path)
    # The question MUST be embedded with the same embedder as the chunks,
    # otherwise the vectors live in different "spaces" and can't be compared.
    embedder = load_embedder(store.embedder_kind, store.embedder_blob)
    query_vec = embedder.embed([question])[0]

    results = store.search(query_vec, s.top_k)
    # Drop weak matches: sending irrelevant text to the LLM invites wrong answers.
    results = [r for r in results if r.score >= s.min_score]

    text = generate(question, results, s.llm_model, s.llm_api_key, s.llm_base_url)
    return Answer(text=text, sources=results)
