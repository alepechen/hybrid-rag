# rag-hybrid

A retrieval-augmented generation (RAG) system that answers questions about a folder of Markdown and PDF files. It searches by meaning (dense embeddings) and by keyword (BM25), merges the two rankings, reranks the results with a cross-encoder, and asks an LLM for a cited answer. If retrieval is too weak, it says it doesn't know without calling the LLM. Retrieval and generation are written by hand; the only LangChain package used is `langchain-text-splitters`.

## Quickstart

Requires Python 3.11 or later. Run these in a virtual environment, from the repo root.

```sh
make install
cp .env.example .env    # then set GEMINI_KEY in .env
make ingest             # rebuilds both collections
make ask Q="What HTTP status code does a RedirectResponse use by default?"
make test               # needs no API key
make lint
```

The first question downloads the reranker model (about 90 MB).

| Command                                            | What it does                                         |
| -------------------------------------------------- | ---------------------------------------------------- |
| `rag ingest [--strategy fixed\|headers] [--reset]` | Indexes the files in `data/docs/`                    |
| `rag ask "..."`                                    | Prints an answer, its sources and a confidence value |
| `rag ask "..." --retrieve-only`                    | Shows the retrieved chunks without calling the LLM   |
| `rag ask "..." --debug`                            | Also shows how each retrieval step ranked the chunks |
| `rag ask "..." --mode hybrid\|dense\|sparse`       | Chooses the retrieval mode                           |
| `rag ask "..." --strategy fixed\|headers`          | Chooses which collection to search                   |
| `rag ask "..." --no-rerank`                        | Keeps the order from before reranking                |

Tunable settings, such as chunk sizes, k values, model names and thresholds, are in [`config.yaml`](config.yaml).

## Architecture

```mermaid
flowchart LR
    Q[Question] --> D[Dense search<br/>Chroma]
    Q --> S[Sparse search<br/>BM25]
    D --> F[Weighted RRF]
    S --> F
    F --> R[Cross-encoder<br/>reranker]
    R --> G{Confidence<br/>at least 0.30?}
    G -- no --> N[I don't know +<br/>places to check]
    G -- yes --> L[LLM] --> A[Cited answer<br/>and sources]
```

This is the default `hybrid` path. `dense` and `sparse` modes use one search and skip fusion.

| Folder              | Contents                                              |
| ------------------- | ----------------------------------------------------- |
| `src/rag/ingest/`   | Loaders, chunkers, dedup, embeddings, indexing        |
| `src/rag/retrieve/` | Dense search, BM25, fusion, reranking, pipeline       |
| `src/rag/generate/` | Prompt, LLM call, confidence gate and answer assembly |

`src/rag/config.py`, `models.py` and `cli.py` hold the settings, shared data models and command line.

## Design decisions

- **Hybrid search:** dense search can miss exact identifiers, while BM25 can miss paraphrases. Using both covers each one's weak spot.
- **RRF instead of score normalization:** BM25 and cosine scores are on different scales. RRF only uses ranks, so the scores don't need to be made comparable.
- **Weights 0.7 / 0.3 and `rrf_k = 60`:** these favor dense search while letting keyword matches affect the ranking. They are starting values and haven't been tuned.
- **Chunk size 800, overlap 120 (characters):** the aim is chunks that are small enough to be specific, with some context carried across splits. These are also untuned.
- **Header path in the indexed text:** both searches index `source | section` along with the chunk text, so headings add keywords and meaning. The LLM receives the raw text, with the file and section in the block's label.
- **BM25 rebuilt from Chroma:** Chroma is the only stored index, so dense and sparse search can't drift apart.
- **Sigmoid confidence and an early gate:** the sigmoid gives one 0–1 scale for the threshold. It is not a calibrated probability. Checking it before the LLM call avoids paying for a request when retrieval is weak. The 0.30 threshold is untuned.
- **Minimal generation:** one prompt, one LLM call and one gate keep this version easy to test. Citation checks come next.

## Testing

Tests cover ingestion, retrieval, generation, configuration and the CLI. They use fakes for the embedding, LLM and reranker models, so they need no API key. The latest development run had 215 passing tests and a clean lint check on Python 3.13.3; Python 3.11 hasn't been tested.

There are no retrieval quality results yet. These come with Task 4.

## Limitations

- **PDF structure:** PDFs have no reliable headers, so the `headers` strategy splits them recursively page by page, with no section path.
- **Duplicates:** only chunks with the same text after lowercasing and collapsing whitespace are caught.
- **Citations:** the prompt asks for them, but the code doesn't check them yet. `Answer.citations` and `Answer.warnings` are always empty.
- **Refusal detection:** the status depends on the reply starting with exactly `I don't know`.
- **Token limit:** replies may be cut off or come back empty at `max_tokens: 600`. In one small test, Gemini reported about 400 tokens beyond the prompt and answer, probably hidden "thinking" tokens. Whether they count toward the limit hasn't been tested.
- **One provider:** only Gemini is supported. Development used a free-tier key, whose rate limits can slow ingestion.
