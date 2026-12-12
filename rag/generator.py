"""Step 6 - Generate: let a language model write the answer from the retrieved chunks.

Why does this step exist?
    Retrieval finds the right *pieces*; the LLM turns them into a clear,
    direct answer in plain language. The prompt tells the model to use ONLY the
    given context, which is what keeps it from making things up ("hallucinating").
"""

from __future__ import annotations

import logging
import time

from .vector_store import SearchResult

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You answer questions using ONLY the provided context. "
    "If the context does not contain the answer, say you don't know. "
    "Cite sources in square brackets like [1] or [2] after the sentences they support. "
    "Keep answers short and clear."
)


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Put numbered context blocks above the question.

    Good:  numbered blocks let the model cite [1], [2]; we can map those back
           to file names for the user.
    Weak:  context order is just "most similar first"; long contexts can bury
           the key fact in the middle ("lost in the middle" effect).
    Next:  re-rank chunks with a cross-encoder, de-duplicate overlapping chunks,
           and trim to a token budget.
    """
    blocks = [f"[{i}] (source: {r.chunk.source})\n{r.chunk.text}" for i, r in enumerate(results, 1)]
    context = "\n\n".join(blocks)
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def generate(question: str, results: list[SearchResult], model: str, api_key: str | None, base_url: str | None) -> str:
    if not results:
        log.warning("no relevant chunks found; refusing to guess")
        return "I couldn't find anything relevant in your documents for that question."
    if not api_key:
        log.info("no LLM API key set; using extractive mode")
        return _extractive_answer(results)

    from openai import OpenAI  # works with any OpenAI-compatible endpoint

    started = time.perf_counter()
    try:
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=30)
        response = client.chat.completions.create(
            model=model,
            temperature=0.1,  # low temperature = stick to the facts, less "creativity"
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, results)},
            ],
        )
    except Exception:
        # In production an LLM outage should degrade gracefully, not crash the app.
        log.exception("LLM call failed (model=%s); falling back to extractive answer", model)
        return _extractive_answer(results)

    usage = getattr(response, "usage", None)
    log.info(
        "LLM %s answered in %.2fs (prompt_tokens=%s, completion_tokens=%s)",
        model, time.perf_counter() - started,
        getattr(usage, "prompt_tokens", "?"), getattr(usage, "completion_tokens", "?"),
    )
    return response.choices[0].message.content.strip()


def _extractive_answer(results: list[SearchResult]) -> str:
    """No API key? Return the best passages instead of a generated answer.

    This keeps the project runnable for free and shows exactly what the model
    WOULD have been given, which is great for debugging retrieval.
    """
    best = results[0]
    return (
        "(No LLM key set, showing the most relevant passage instead.)\n\n"
        f"{best.chunk.text}\n\n[1] {best.chunk.source}"
    )
