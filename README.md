<p align="center">
  <img src="docs/images/banner.png" alt="Calm RAG: ask questions about your own documents" width="100%">
</p>

<p align="center">
  <a href="https://www.youtube.com/@TheCalmEngineerTech"><img src="https://img.shields.io/badge/YouTube-The%20Calm%20Engineer-ff6b4a?style=flat-square" alt="YouTube"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-0d9488?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/runs%20offline-yes-f5b74d?style=flat-square" alt="Runs offline">
  <img src="https://img.shields.io/badge/license-MIT-64748b?style=flat-square" alt="MIT license">
</p>

**Calm RAG** is a tiny Retrieval-Augmented Generation project you can read in one sitting. Every file is one step of the pipeline, and every function explains **why it exists**, **what's good about it**, **what's weak**, and **how you'd improve it**.

It runs **completely offline** out of the box (no API key, no model download), so you can learn first and plug in a real LLM later.

---

## Why RAG? (the problem it solves)

A language model only knows what it was trained on. Ask it about **your** company docs, your notes or last week's policy change, and it will either say it doesn't know or, worse, **confidently make something up**.

You could retrain the model on your documents, but that is slow, expensive and goes stale the day a document changes.

**RAG fixes this cheaply:** before the model answers, we **search your documents** for the most relevant passages and **paste them into the prompt**. The model answers from that context and cites where it came from.

> Think of it as an **open-book exam**. The model doesn't need to memorise your documents. It just needs to be good at reading the right page.

---

## How it works

<p align="center">
  <img src="docs/images/architecture.png" alt="Calm RAG architecture: ingest documents once, then ask questions" width="100%">
</p>

| Step | File | What it does | Why it's needed |
| --- | --- | --- | --- |
| 1. Load | [`rag/loader.py`](rag/loader.py) | Reads `.md` / `.txt` files and remembers each file's path | The model has never seen your docs; the path becomes the citation |
| 2. Chunk | [`rag/chunker.py`](rag/chunker.py) | Splits text into ~800-character overlapping pieces | Small focused pieces are easier to search and fit in the prompt |
| 3. Embed | [`rag/embedder.py`](rag/embedder.py) | Turns each chunk into a vector of numbers | Computers can compare numbers fast; similar text gets similar vectors |
| 4. Store | [`rag/vector_store.py`](rag/vector_store.py) | Saves all vectors and finds the closest ones to a question | Embedding is slow, so do it once and reuse it |
| 5. Retrieve | [`rag/pipeline.py`](rag/pipeline.py) | Embeds the question, takes the top-k chunks, drops weak matches | Only relevant text should reach the model |
| 6. Generate | [`rag/generator.py`](rag/generator.py) | Builds a prompt with numbered context and asks the LLM | Turns raw passages into a clear, cited answer |

Want every function explained line by line? Read **[the full walkthrough](docs/WALKTHROUGH.md)**.

---

## Quick start

```bash
git clone https://github.com/TheCalmEngineerTech/calm-rag.git
cd calm-rag
pip install -r requirements.txt

python app.py ingest                                   # build the index from ./data
python app.py ask "How do private servers reach the internet?"
python app.py chat                                     # ask questions in a loop
```

Logs go to stderr (timings, chunk counts, which chunks were retrieved), the answer goes to stdout:

```text
16:34:36 INFO    rag.pipeline: retrieved 4 chunks, kept 1 above min_score=0.05
16:34:36 DEBUG   rag.pipeline:   0.134  data/networking.md#0
16:34:36 INFO    rag.generator: no LLM API key set; using extractive mode
16:34:36 INFO    rag.pipeline: answered in 0.61s
```

Example output (offline mode):

```text
(No LLM key set, showing the most relevant passage instead.)

A VPC (Virtual Private Cloud) is your own private network inside the cloud...
Servers in private subnets reach the internet through a NAT gateway,
which only allows outbound connections.

Sources:
  [1] data/networking.md  (score 0.29)
```

### Use your own documents

Drop any `.md` or `.txt` files into `data/`, then run `python app.py ingest` again.

### Turn on a real LLM answer

Any OpenAI-compatible API works (OpenAI, Google Gemini, Groq, a local Ollama server...):

```bash
export RAG_LLM_API_KEY="your-key"
export RAG_LLM_MODEL="gpt-4o-mini"            # or your provider's model name
# export RAG_LLM_BASE_URL="https://..."       # only for non-OpenAI providers
python app.py ask "What should I do if an access key leaks?"
```

### Switch to meaning-aware embeddings

```bash
pip install sentence-transformers
export RAG_EMBEDDER=sbert
python app.py ingest
```

Ask the same question with `tfidf` and with `sbert` and compare the sources. TF-IDF matches **words**; SBERT matches **meaning** ("car" ≈ "vehicle"). Seeing that difference yourself is the best lesson in this repo.

---

## Settings

Every knob lives in [`rag/config.py`](rag/config.py) and can be changed with an environment variable:

| Variable | Default | What it changes |
| --- | --- | --- |
| `RAG_CHUNK_SIZE` | `800` | Characters per chunk: smaller is more precise, bigger keeps more context |
| `RAG_CHUNK_OVERLAP` | `150` | Characters shared between neighbouring chunks |
| `RAG_TOP_K` | `4` | How many chunks are sent to the model |
| `RAG_MIN_SCORE` | `0.05` | Chunks below this similarity are ignored |
| `RAG_EMBEDDER` | `tfidf` | `tfidf` (offline) or `sbert` (neural) |
| `RAG_LLM_MODEL` | `gpt-4o-mini` | Model used when an API key is set |
| `RAG_LOG_LEVEL` | `INFO` | `DEBUG` also logs every retrieved chunk with its score |

---

## Project structure

```text
calm-rag/
├── app.py               # command line: ingest / ask / chat
├── rag/
│   ├── config.py        # all settings in one place
│   ├── loader.py        # 1. load documents
│   ├── chunker.py       # 2. split into chunks
│   ├── embedder.py      # 3. text -> vectors (TF-IDF or SBERT)
│   ├── vector_store.py  # 4. save + search vectors
│   ├── pipeline.py      # 5. ingest() and ask() glue everything together
│   └── generator.py     # 6. prompt + LLM answer with citations
├── data/                # sample cloud docs (replace with yours)
├── production/          # how companies upgrade each step, in runnable code
│   ├── access_control.py
│   ├── hybrid_search.py
│   ├── evaluate.py + golden_set.json
│   └── incremental_index.py
├── tests/               # small tests for each step
└── docs/
    ├── WALKTHROUGH.md   # every function explained: why, good, weak, next
    └── images/
```

---

## What's deliberately simple (and how to grow it)

This project trades power for readability. Each limitation is a lesson:

| Simple choice here | Real-world upgrade | Why you'd upgrade |
| --- | --- | --- |
| Character-based chunking | Token-aware or Markdown-header-aware chunking | Respects model limits and document structure |
| TF-IDF keyword vectors | Neural embeddings (SBERT, OpenAI, Vertex AI) | Matches meaning, not just exact words |
| NumPy brute-force search | FAISS, Chroma, pgvector, Vertex AI Vector Search | Stays fast with millions of chunks |
| Top-k by similarity only | Hybrid search (keywords + vectors) and a re-ranker | Better precision on tricky questions |
| No evaluation | A small question/answer test set with scores | You can't improve what you don't measure |
| Plain text only | PDF, HTML, Word parsers | Real documents come in many formats |

## From tutorial to company: the `production/` folder

Saying "companies do access control" is easy. Each file in [`production/`](production) **shows it in runnable code**, starting with why the simple version breaks:

| Run this | What it teaches | Why companies need it |
| --- | --- | --- |
| `python -m production.access_control` | Filter chunks by the user's groups **before** ranking | Stops an intern's question from retrieving manager-only HR docs |
| `python -m production.hybrid_search` | Keyword + fuzzy search merged with Reciprocal Rank Fusion | Error codes like `ERR_503` and vague questions both get found |
| `python -m production.evaluate` | recall@k and MRR on a golden question set | You can prove a change helped instead of guessing |
| `python -m production.incremental_index` | Content hashes to re-embed only changed files | Saves hours and money on big document sets; removes deleted docs |

Example from `evaluate`:

```text
PASS  What should I do if an access key leaks on GitHub?  ->  ['security.md', 'security.md', 'cloud_basics.md']
recall@3 = 1.00   MRR = 1.00   (8 questions)
```

### RAG vs fine-tuning vs long context

**RAG for knowledge, fine-tuning for behaviour.** Use RAG when answers must come from large, private or changing documents with citations. Use fine-tuning to teach a style or format, not facts. Pasting whole documents into the prompt works for a few short files but gets slow and expensive fast. The walkthrough covers [how companies run RAG in production](docs/WALKTHROUGH.md#how-rag-is-done-in-real-companies): access control, evaluation, monitoring and managed services.

---

## Run the tests

```bash
python -m pytest -q
```

---

## Learn with the videos

This repo is part of **The Calm Engineer** YouTube series *"Code, Calmly"*: real projects, read slowly, explained simply.

▶️ [youtube.com/@TheCalmEngineerTech](https://www.youtube.com/@TheCalmEngineerTech)

If this helped you, a ⭐ on the repo helps others find it.

## License

[MIT](LICENSE): use it, change it, learn from it.
