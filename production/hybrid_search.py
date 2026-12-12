"""Company upgrade #2 - Hybrid search (keywords + meaning) with Reciprocal Rank Fusion.

THE SIMPLE VERSION (rag/vector_store.py):
    One kind of similarity decides the ranking.

WHY THAT BREAKS IN A COMPANY:
    Real questions mix two kinds of words:
      - exact terms: error codes, product names, ticket IDs ("ERR_503", "pgvector")
      - fuzzy meaning: "my site is down", "can't log in"
    Keyword search nails the first and misses the second; vector search does the
    opposite. Using only one means some questions always fail.

HOW COMPANIES DO IT:
    Run BOTH searches, then merge the two ranked lists with Reciprocal Rank
    Fusion (RRF): each chunk scores 1 / (k + rank) in every list it appears in.
    RRF needs no score calibration (keyword and vector scores aren't comparable),
    which is why it's the default in Elasticsearch, OpenSearch, Azure AI Search
    and many others.

    Here the two retrievers are word-level TF-IDF (exact keywords) and
    character-level TF-IDF (tolerant to typos and word forms), so it runs offline.
    In production, swap the second one for neural embeddings (RAG_EMBEDDER=sbert).

Run it:  python -m production.hybrid_search
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def rank(vectorizer, docs: list[str], query: str) -> tuple[list[int], np.ndarray]:
    matrix = vectorizer.fit_transform(docs)
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    return list(np.argsort(-scores)), scores


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Merge several rankings. k=60 is the value from the original RRF paper:
    it stops the #1 result of a single list from dominating everything."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + position + 1)
    return sorted(scores, key=scores.get, reverse=True)


def demo() -> None:
    docs = [
        "ERR_503 means the load balancer found no healthy backend servers.",
        "Rotate access keys every 90 days and store them in a secret manager.",
        "Use a CDN so images load quickly for users far away.",
    ]
    for query in ["what does ERR503 mean", "how often should access keys be rotated"]:
        k_order, k_scores = rank(TfidfVectorizer(), docs, query)
        f_order, f_scores = rank(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)), docs, query)
        fused = reciprocal_rank_fusion([k_order, f_order])
        print(f"\nQuestion: {query}")
        if k_scores[k_order[0]] == 0:
            print("  keyword best : (no keyword match at all)")
        else:
            print(f"  keyword best : {docs[k_order[0]][:45]}...  (score {k_scores[k_order[0]]:.2f})")
        print(f"  fuzzy best   : {docs[f_order[0]][:45]}...  (score {f_scores[f_order[0]]:.2f})")
        print(f"  hybrid best  : {docs[fused[0]][:45]}...")
    print("\nKeyword search scores 0 on 'ERR503' because the doc says 'ERR_503'."
          "\nThe fuzzy retriever still finds it, and hybrid keeps the best of both.")


if __name__ == "__main__":
    demo()
