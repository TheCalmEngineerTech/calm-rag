"""Step 1 - Load: read raw documents from disk.

Why does this step exist?
    The model has never seen YOUR documents. Before we can search them, we need
    them as plain text, each one tagged with where it came from (its "source").
    Keeping the source lets us show citations later, which is what makes RAG
    answers trustworthy.
"""

from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".txt", ".md"}


@dataclass
class Document:
    text: str
    source: str  # file path, shown to the user as a citation


def load_documents(data_dir: str) -> list[Document]:
    """Read every .txt / .md file under data_dir (recursively).

    Good:  simple, predictable, keeps the source path.
    Weak:  only plain text. Real projects also need PDF, HTML, Word, etc.
    Next:  add parsers (pypdf, BeautifulSoup) behind this same function, so the
           rest of the pipeline never changes.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data folder not found: {root.resolve()}")

    docs = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:  # skip empty files instead of creating empty chunks
                docs.append(Document(text=text, source=str(path)))
    return docs
