"""Company upgrade #1 - Access control (permission-aware retrieval).

THE SIMPLE VERSION (rag/pipeline.py):
    Everyone searches every chunk.

WHY THAT BREAKS IN A COMPANY:
    Put HR salary docs and engineering docs in the same index, and an intern's
    innocent question ("how are bonuses calculated?") can retrieve a manager-only
    chunk. The LLM will happily summarise it. This is the #1 enterprise RAG risk.

HOW COMPANIES DO IT:
    1. Every chunk carries the groups allowed to read it (copied from the source
       system: Google Drive sharing, SharePoint permissions, Confluence spaces).
    2. At question time, FILTER chunks by the user's groups BEFORE ranking.
       Never filter after generation: by then the model has already seen the text.

Run it:  python -m production.access_control
"""

from dataclasses import dataclass, field

import numpy as np

from rag.chunker import Chunk
from rag.embedder import TfidfEmbedder


@dataclass
class SecureChunk(Chunk):
    allowed_groups: set[str] = field(default_factory=lambda: {"everyone"})


def permitted(chunk: SecureChunk, user_groups: set[str]) -> bool:
    """A user may read a chunk if they share at least one group with it."""
    return bool(chunk.allowed_groups & (user_groups | {"everyone"}))


def secure_search(question: str, chunks: list[SecureChunk], embedder, user_groups: set[str], top_k: int = 2):
    # Step 1: filter FIRST, so forbidden text can never reach the model.
    visible = [c for c in chunks if permitted(c, user_groups)]
    if not visible:
        return []
    # Step 2: rank only what this user is allowed to see.
    vectors = embedder.embed([c.text for c in visible])
    scores = vectors @ embedder.embed([question])[0]
    order = np.argsort(-scores)[:top_k]
    return [(visible[i], float(scores[i])) for i in order]


def demo() -> None:
    chunks = [
        SecureChunk("Annual bonuses are 10-20% of salary, decided by managers in March.", "hr/bonus_policy.md", 0, {"hr", "managers"}),
        SecureChunk("Bonuses for open-source contributions are announced at the all-hands.", "eng/handbook.md", 0, {"everyone"}),
        SecureChunk("Production deploys need two approvals in the CI pipeline.", "eng/deploys.md", 0, {"engineering"}),
    ]
    embedder = TfidfEmbedder().fit([c.text for c in chunks])
    question = "How are bonuses calculated?"

    for name, groups in [("Intern (engineering)", {"engineering"}), ("Manager", {"managers"})]:
        print(f"\n{name} asks: {question}")
        for chunk, score in secure_search(question, chunks, embedder, groups):
            print(f"  {score:.2f}  {chunk.source}")


if __name__ == "__main__":
    demo()
