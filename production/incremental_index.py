"""Company upgrade #4 - Incremental indexing: only re-embed what changed.

THE SIMPLE VERSION (rag/pipeline.py):
    `ingest` re-reads and re-embeds EVERY document every time.

WHY THAT BREAKS IN A COMPANY:
    With 200,000 documents, re-embedding everything nightly costs hours and real
    money (embedding APIs bill per token), just to pick up the 300 files that
    actually changed. Deleted documents must also disappear from search, or the
    assistant keeps quoting policies that no longer exist.

HOW COMPANIES DO IT:
    Keep a manifest: file -> content hash. On each run compare it with disk:
      new or changed files -> embed and upsert their chunks
      deleted files        -> delete their chunks from the vector database
      unchanged files      -> skip (most of them)

Run it:  python -m production.incremental_index
"""

import hashlib
import json
from pathlib import Path

MANIFEST = Path("index/manifest.json")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_changes(data_dir: str) -> dict[str, list[str]]:
    old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    current = {str(p): file_hash(p) for p in sorted(Path(data_dir).rglob("*")) if p.suffix in {".md", ".txt"}}
    plan = {
        "add_or_update": [f for f, h in current.items() if old.get(f) != h],
        "delete": [f for f in old if f not in current],
        "unchanged": [f for f, h in current.items() if old.get(f) == h],
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(current, indent=2))
    return plan


if __name__ == "__main__":
    plan = plan_changes("data")
    for action, files in plan.items():
        print(f"{action:14} {len(files)}  {files}")
    print("\nRun it again without changing anything: everything moves to 'unchanged'.")
