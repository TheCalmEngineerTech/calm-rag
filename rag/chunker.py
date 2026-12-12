"""Step 2 - Chunk: split long documents into small, searchable pieces.

Why does this step exist?
    1. Models have a limited context window, so we can't paste whole books.
    2. Search works better on small, focused pieces: a 50-page PDF "matches"
       everything a little; a 200-word chunk matches one idea strongly.
    3. Smaller context = cheaper and faster LLM calls.

The trade-off (the most important tuning decision in RAG):
    chunks too small -> each one lacks context ("it" with no idea what "it" is)
    chunks too big   -> search gets fuzzy and you waste the context window
"""

import re
from dataclasses import dataclass

from .loader import Document

_SENTENCE_END = re.compile(r"[.!?]\s+")


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int  # position inside its document, handy for debugging


def chunk_documents(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    """Split each document into overlapping chunks of about `size` characters.

    Why overlap? If an important sentence sits right on a boundary, overlap makes
    sure it appears whole in at least one chunk.
    """
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    for doc in docs:
        for i, piece in enumerate(_split_text(doc.text, size, overlap)):
            chunks.append(Chunk(text=piece, source=doc.source, chunk_id=i))
    return chunks


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    """Paragraph-aware splitting.

    Good:  we first try to cut at paragraph breaks, then sentence ends, so a
           chunk rarely stops in the middle of a thought.
    Weak:  counts characters, not tokens, and knows nothing about headings or
           tables.
    Next:  token-based splitting, Markdown-header-aware splitting, or
           "semantic chunking" (split where the topic changes).
    """
    text = text.strip()
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer the last paragraph break, then sentence end, inside the window.
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "))
            if cut > size // 2:  # only accept a cut that keeps the chunk reasonably big
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # step back by `overlap`, but always move forward
        # Prefer starting the next chunk at a sentence start inside the overlap...
        match = _SENTENCE_END.search(text, start, end)
        if match:
            start = match.end()
        # ...and never in the middle of a word.
        while start < end and not text[start - 1].isspace():
            start += 1
    return pieces
