# Calm RAG: the full walkthrough

Read this next to the code. For every file you'll find **why it exists**, **what each function does**, **what's good**, **what's weak**, and **what to do next**.

<p align="center"><img src="images/architecture.png" alt="Calm RAG architecture" width="100%"></p>

---

## The big picture in one paragraph

RAG has two phases. **Ingest** runs once: we read documents, cut them into chunks, turn each chunk into a vector, and save those vectors. **Ask** runs every time someone asks something: we turn the question into a vector with the *same* embedder, find the closest chunk vectors, paste those chunks into a prompt, and let an LLM write the answer with citations.

---

## `rag/config.py`: the control panel

**Why it exists:** RAG quality is decided by a few numbers. Putting them in one place (and making each overridable by an environment variable) means you can experiment without touching code.

| Setting | Why it matters |
| --- | --- |
| `chunk_size` | The single most important tuning knob. Too small and chunks lose context; too big and search gets fuzzy. |
| `chunk_overlap` | Stops important sentences being cut in half at chunk boundaries. |
| `top_k` | More chunks = more context but more noise and cost. |
| `min_score` | A safety net: if nothing is relevant, send nothing, rather than misleading the model. |
| `embedder` | Lets you compare keyword (`tfidf`) vs meaning (`sbert`) retrieval. |

- **Good:** frozen dataclass, so settings can't change by accident mid-run.
- **Weak:** no validation (a negative `top_k` would fail later, not here).
- **Next:** validate values with `pydantic-settings` and fail early with a clear message.

---

## `rag/loader.py`: Step 1, Load

**Why it exists:** the model has never seen your documents. We need their text, and we need to remember **where each piece came from** so answers can cite sources.

### `load_documents(data_dir)`
Walks the folder recursively, reads every `.txt` and `.md` file, skips empty files, and returns `Document(text, source)` objects.

- **Good:** `sorted(...)` makes runs repeatable (same order every time, so the same index); `errors="ignore"` stops one badly-encoded file from crashing everything.
- **Weak:** only plain text. No PDFs, web pages or Word files.
- **Next:** add parsers (`pypdf`, `BeautifulSoup`, `python-docx`) *inside this function*, so nothing else in the pipeline needs to change. That's the benefit of one job per file.

---

## `rag/chunker.py`: Step 2, Chunk

**Why it exists:** you can't paste a whole book into a prompt, and searching small focused pieces is far more accurate than searching big blurry documents.

### `chunk_documents(docs, size, overlap)`
Loops over documents and splits each one, keeping the source and a `chunk_id` (its position, handy for debugging).

- **Good:** refuses `overlap >= size`, which would otherwise loop forever.

### `_split_text(text, size, overlap)`
The real work. It takes a window of `size` characters, then **moves the cut back** to the last paragraph break or sentence end inside the window, so a chunk rarely stops mid-thought. The next chunk starts `overlap` characters earlier, but is nudged forward to the start of a sentence and never begins mid-word.

- **Good:** paragraph- and sentence-aware, cheap, no dependencies.
- **Weak:** counts **characters**, but models count **tokens**; it ignores headings, lists and tables.
- **Next:** token-based splitting (e.g. with `tiktoken`), Markdown-header-aware splitting (keep the heading with each chunk), or *semantic chunking* (split where the topic changes).

> **Try it:** set `RAG_CHUNK_SIZE=300`, re-ingest, and ask the same question. Notice how answers get more precise but lose surrounding context.

---

## `rag/embedder.py`: Step 3, Embed

**Why it exists:** computers can't compare *meaning*, but they can compare lists of numbers very fast. An embedding maps text to a vector so that similar text ends up close together.

### `TfidfEmbedder`
Classic keyword statistics: words that are frequent in a chunk but rare overall get high weight. `ngram_range=(1, 2)` also catches two-word terms like "load balancer".

- **Good:** offline, instant, surprisingly strong for technical text full of exact terms.
- **Weak:** no understanding of meaning. "car" and "vehicle" are unrelated to it. It also has to `fit` on your corpus, so its vocabulary is saved with the index (`dumps` / `loads`).

### `SbertEmbedder`
A small pre-trained neural network (`all-MiniLM-L6-v2` by default) that maps sentences with similar *meaning* to nearby vectors.

- **Good:** handles synonyms and paraphrases; no training needed.
- **Weak:** first run downloads a model; slower than TF-IDF on CPU.

### `_normalize(v)`
Scales every vector to length 1, so cosine similarity becomes a plain dot product. That's what makes search a single fast matrix multiplication. It also guards against division by zero for empty text.

### `make_embedder` / `load_embedder`
Small factories, so the rest of the code never needs `if tfidf ... else ...`.

- **Next:** add a cloud embedding API (OpenAI, Vertex AI) as a third class with the same `fit` / `embed` / `dumps` methods; nothing else changes.

---

## `rag/vector_store.py`: Step 4, Store and search

**Why it exists:** embedding is the slow part. We do it once, save the vectors, and every question afterwards only embeds a short question.

### `VectorStore.search(query_vector, top_k)`
`self.vectors @ query_vector` computes the similarity with **every** chunk in one step. `np.argpartition` then finds the best `k` without sorting the whole list, and we sort only those `k`.

- **Good:** exact results, easy to read, no database to install.
- **Weak:** brute force (checks every chunk) and everything lives in memory. Fine for thousands of chunks, not millions.
- **Next:** FAISS, Chroma, pgvector or Vertex AI Vector Search use *approximate nearest neighbour* indexes (HNSW, IVF) to stay fast at scale.

### `save(path)` / `load(path)`
Stores vectors, chunk text and the embedder in one compressed `.npz` file, with `allow_pickle=False` on load for safety.

- **Good:** one portable file; the embedder is saved **with** the vectors, so a question is always embedded the same way as the chunks.
- **Weak:** the whole index is rewritten on every ingest, with no incremental updates.
- **Next:** store a hash per document and re-embed only files that changed.

---

## `rag/pipeline.py`: Step 5, the glue

**Why it exists:** keeps the "story" of RAG readable in two functions, while each step stays in its own file.

### `ingest(settings)`
load → chunk → fit embedder → embed → save. Prints a one-line summary so you can see how many chunks you made.

### `ask(question, settings, store=None)`
Loads the index (or reuses one passed in), rebuilds the **same** embedder, embeds the question, searches, **filters out weak matches** with `min_score`, then calls the generator.

- **Good:** the comment on "same embedder" captures the most common RAG bug: embedding questions and chunks with different models.
- **Weak:** retrieval is similarity-only. Duplicate or near-duplicate chunks can fill all `k` slots.
- **Next:** hybrid search (keyword + vector), a cross-encoder **re-ranker**, and de-duplication (MMR) for more diverse context.

---

## `rag/generator.py`: Step 6, Generate

**Why it exists:** retrieval finds the right *pieces*; the LLM turns them into a clear answer. The system prompt's "use ONLY the provided context" rule is what reduces hallucination.

### `build_prompt(question, results)`
Numbers each chunk `[1]`, `[2]`... with its source, then adds the question. Numbered blocks let the model cite sources the user can check.

- **Weak:** no token budget; long contexts can bury the key fact in the middle ("lost in the middle").
- **Next:** trim to a token budget, put the best chunk first *and* last, re-rank.

### `generate(...)`
No results → an honest "couldn't find anything". No API key → `_extractive_answer`. Otherwise calls any OpenAI-compatible endpoint with `temperature=0.1` (stick to facts).

- **Good:** provider-agnostic: works with OpenAI, Gemini, Groq or a local Ollama by changing `RAG_LLM_BASE_URL`.

### `_extractive_answer(results)`
Returns the best passage itself. This keeps the project free to run, and it shows exactly what the model would have received, which is the best way to debug retrieval.

---

## `app.py`: the command line

`ingest`, `ask` and `chat` sub-commands built with `argparse`. `print_answer` shows the answer plus every source with its similarity score. Seeing scores builds intuition for what "relevant" means numerically.

- **Next:** a small web UI (FastAPI + a simple page) or deployment to **Cloud Run** with the index stored in Cloud Storage. That's a future video.

---

## Logging: seeing what the pipeline did

Every step logs with Python's `logging` module (configured in `app.py`): documents loaded, chunk count, embedding time, how many chunks were retrieved and kept, which LLM answered and how many tokens it used. Logs go to **stderr** so they never mix with the answer on stdout.

- **Why it matters:** when an answer is wrong, the first question is always "which chunks did it see?". `RAG_LOG_LEVEL=DEBUG` prints every retrieved chunk with its score.
- **Good:** if the LLM API fails, `generator.py` logs the full error and falls back to the extractive answer instead of crashing.
- **Next (company version):** structured JSON logs with a request ID, sent to Cloud Logging / CloudWatch, plus dashboards for latency, token cost and "no relevant chunk" rate.

---

## `tests/test_pipeline.py`: proof it works

Four tests that each protect one promise: chunks respect size and keep sources, bad settings fail fast, search ranks the most similar chunk first, and the full pipeline works offline end to end.

---

## Ideas to make it production-ready

1. **Evaluate:** write 20 real questions with expected sources; measure how often the right chunk is in the top-k (*recall@k*).
2. **Better retrieval:** hybrid search + re-ranker.
3. **Better chunks:** header-aware chunking; keep titles with each chunk.
4. **Scale:** move vectors to a real vector database.
5. **Freshness:** incremental re-indexing when files change.
6. **Safety:** strip secrets or personal data before indexing; restrict which documents each user can retrieve.
7. **Observability:** log questions, retrieved chunk IDs and scores to see where answers go wrong.

---

## How RAG is done in real companies

### When to use what

| Approach | Use it when | Pros | Cons |
| --- | --- | --- | --- |
| **Plain prompt** | General knowledge questions | Zero setup | Knows nothing about your data; may invent answers |
| **Long context** (paste the whole doc) | A few short documents, one-off questions | Simple, no index | Expensive per question, slow, breaks with many docs |
| **RAG** | Large or changing private documents; answers must cite sources | Fresh data (just re-index), cheap, auditable citations | Answer quality is capped by retrieval quality |
| **Fine-tuning** | You need a style, format or skill, not new facts | Consistent tone and format | Costly, slow to update, doesn't reliably add facts |
| **RAG + fine-tuning** | Mature products needing both company facts and house style | Best quality | Most complex to build and run |

Rule of thumb used by most teams: **RAG for knowledge, fine-tuning for behaviour.** Start with RAG.

### What a corporate RAG system adds on top of this repo

1. **Access control:** each chunk carries who may see it (team, role). Retrieval filters by the asking user's permissions, otherwise an intern could retrieve HR salary docs. This is the #1 enterprise requirement.
2. **Data pipelines:** connectors pull from Confluence, SharePoint, Google Drive, Jira and databases on a schedule, with incremental re-indexing.
3. **PII and secrets handling:** personal data and keys are detected and masked before indexing.
4. **Managed services:** many teams use Vertex AI Search / Vertex AI RAG Engine (Google Cloud), Amazon Bedrock Knowledge Bases or Azure AI Search instead of building everything.
5. **Evaluation:** a fixed test set of real questions, scored on retrieval (did we fetch the right chunk?) and answer quality (faithful to sources? helpful?) before every change ships.
6. **Observability and feedback:** log question, retrieved chunk IDs, scores, latency and cost; thumbs up/down from users feeds the test set.
7. **Guardrails:** refuse when context is missing, block prompt-injection text found inside documents, limit output to approved topics.
8. **Cost control:** cache frequent answers, use a small model for easy questions, cap tokens.

### Best practices checklist

- Measure retrieval first; most "the AI is wrong" bugs are actually "we fetched the wrong chunk".
- Keep titles and section headings inside chunks.
- Use hybrid search (keywords + vectors) for technical content full of product names and error codes.
- Always show sources; users trust answers they can verify.
- Re-index on a schedule, and delete chunks from removed documents.
- Version your index and prompts so you can roll back.
