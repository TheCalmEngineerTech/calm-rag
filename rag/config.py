"""All the knobs of the pipeline in one place.

Why a config file?
    RAG quality depends on a handful of numbers (chunk size, overlap, how many
    chunks to retrieve). Keeping them together makes experiments easy: change one
    value, re-run, compare answers. Every value can be overridden with an
    environment variable, so you never edit code just to try something.
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Where your source documents live (.txt and .md files).
    data_dir: str = os.getenv("RAG_DATA_DIR", "data")
    # Where the built index is saved, so we only embed once.
    index_path: str = os.getenv("RAG_INDEX_PATH", "index/store.npz")

    # Chunking: ~800 characters is roughly 150-200 words, about one idea.
    chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "800"))
    # Overlap keeps a sentence that crosses a boundary in both chunks.
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))

    # Retrieval: how many chunks we hand to the model.
    top_k: int = int(os.getenv("RAG_TOP_K", "4"))
    # Chunks scoring below this are treated as "not relevant".
    min_score: float = float(os.getenv("RAG_MIN_SCORE", "0.05"))

    # "tfidf" runs offline with no downloads; "sbert" uses a real neural
    # embedding model (better meaning-matching, needs a one-time download).
    embedder: str = os.getenv("RAG_EMBEDDER", "tfidf")
    sbert_model: str = os.getenv("RAG_SBERT_MODEL", "all-MiniLM-L6-v2")

    # Generation: any OpenAI-compatible API (OpenAI, Gemini, Groq, Ollama...).
    # With no API key we fall back to "extractive" mode (quote the best chunks).
    llm_model: str = os.getenv("RAG_LLM_MODEL", "gpt-4o-mini")
    llm_base_url: str | None = os.getenv("RAG_LLM_BASE_URL")
    llm_api_key: str | None = os.getenv("RAG_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")


settings = Settings()
