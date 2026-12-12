"""Company upgrade #3 - Evaluation: measure before you change anything.

THE SIMPLE VERSION:
    Ask a question, eyeball the answer, feel good.

WHY THAT BREAKS IN A COMPANY:
    You change the chunk size to fix one question and silently break ten others.
    Without numbers, every "improvement" is a guess.

HOW COMPANIES DO IT:
    Keep a fixed "golden set": real user questions + the source that SHOULD be
    retrieved. On every change (new chunk size, new embedder, new prompt) re-run
    it in CI and compare:
      - recall@k : was the right source in the top k results?   (retrieval quality)
      - MRR      : how high was it ranked on average?            (ranking quality)
    Teams then add answer-level checks (faithfulness, helpfulness), often scored
    by a second LLM, and track all of it over time.

Run it:  python -m production.evaluate
Try it:  RAG_CHUNK_SIZE=300 python -m production.evaluate   -> did it get better or worse?
"""

import json
from pathlib import Path

from rag.config import settings
from rag.embedder import load_embedder
from rag.pipeline import ingest

GOLDEN_SET = Path(__file__).with_name("golden_set.json")


def evaluate(k: int = 3) -> dict:
    store = ingest(settings)
    embedder = load_embedder(store.embedder_kind, store.embedder_blob)
    cases = json.loads(GOLDEN_SET.read_text())

    hits, reciprocal_ranks = 0, []
    for case in cases:
        results = store.search(embedder.embed([case["question"]])[0], top_k=k)
        sources = [Path(r.chunk.source).name for r in results]
        found = case["expected_source"] in sources
        hits += found
        reciprocal_ranks.append(1 / (sources.index(case["expected_source"]) + 1) if found else 0.0)
        print(f"{'PASS' if found else 'MISS'}  {case['question']}  ->  {sources}")

    report = {"recall@k": hits / len(cases), "mrr": sum(reciprocal_ranks) / len(cases), "k": k, "cases": len(cases)}
    print(f"\nrecall@{k} = {report['recall@k']:.2f}   MRR = {report['mrr']:.2f}   ({len(cases)} questions)")
    return report


if __name__ == "__main__":
    evaluate()
