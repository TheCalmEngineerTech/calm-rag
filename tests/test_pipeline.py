"""Small tests that protect the most important behaviour of each step."""

import numpy as np

from rag.chunker import chunk_documents
from rag.config import Settings
from rag.embedder import TfidfEmbedder
from rag.loader import Document
from rag.pipeline import ask, ingest
from rag.vector_store import VectorStore


def test_chunks_respect_size_and_keep_source():
    doc = Document(text="word " * 1000, source="a.md")
    chunks = chunk_documents([doc], size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    assert all(c.source == "a.md" for c in chunks)


def test_overlap_must_be_smaller_than_size():
    try:
        chunk_documents([Document("x", "a")], size=100, overlap=100)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_search_returns_most_similar_first():
    texts = ["load balancer spreads traffic", "encryption protects data", "vpc private network"]
    emb = TfidfEmbedder().fit(texts)
    from rag.chunker import Chunk

    chunks = [Chunk(t, f"{i}.md", 0) for i, t in enumerate(texts)]
    store = VectorStore(emb.embed(texts), chunks, "tfidf", emb.dumps())
    results = store.search(emb.embed(["what does a load balancer do"])[0], top_k=2)
    assert results[0].chunk.text == texts[0]
    assert results[0].score >= results[1].score


def test_end_to_end_offline(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "nat.md").write_text("A NAT gateway lets private servers reach the internet for outbound traffic only.")
    (tmp_path / "data" / "iam.md").write_text("IAM decides who can do what. Use least privilege.")
    s = Settings(data_dir=str(tmp_path / "data"), index_path=str(tmp_path / "idx.npz"), llm_api_key=None)
    ingest(s)
    answer = ask("How do private servers reach the internet?", s)
    assert "nat.md" in answer.sources[0].chunk.source
    assert np.isfinite(answer.sources[0].score)
