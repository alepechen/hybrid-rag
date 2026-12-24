# rag-hybrid

A small retrieval-augmented generation (RAG) system that answers questions about a folder of Markdown and PDF files. It searches by meaning (dense embeddings) and by keyword (BM25), merges the two rankings, reranks the results with a cross-encoder, and asks an LLM for a cited answer. If retrieval is too weak, it says it doesn't know without calling the LLM. Retrieval, fusion, the confidence gate, citation checks, dedup and evaluation are written by hand. LangChain is used only where a maintained package replaces code we would otherwise own: `langchain-text-splitters` for chunking, `langchain-experimental` for semantic chunking, `langchain-openai` for the chat and embedding clients (with their retries), and the Langfuse callback handler for tracing. There are no agents, no LangGraph and no chains, and no direct dependency on `langchain-community` or `langchain-classic`.

## Status

| Task                        | Scope                                                          | Status                                           |
| --------------------------- | -------------------------------------------------------------- | ------------------------------------------------ |
| 0. Setup                    | Package, config, shared models, CLI                            | Done                                             |
| 1. Ingestion                | Loaders, two chunkers, dedup, cached embeddings, Chroma index  | Done                                             |
| 2. Retrieval                | Dense, BM25, weighted RRF, cross-encoder reranker              | Done                                             |
| 3. Generation               | Confidence gate, grounded prompt, LLM call, `rag ask` output   | Implemented; final manual check pending          |
| 4. Evaluation               | 15-question retrieval and end-to-end eval                      | Retrieval eval done; end-to-end not run          |
| 5. README and stretch goals | Final write-up with results                                    | Not started                                      |
| 6. Tracing                  | Optional Langfuse traces: spans, tokens, grouping, trace link  | Implemented; manual check pending                |
| 7. Chunking and dedup       | Semantic chunker, near-duplicate removal (no processed copies) | Implemented; not yet run on the corpus           |
| 8. Citation check           | Deterministic `[n]` check, cited sources, eval warnings        | Implemented; manual check pending                |
| Confidence scorer           | Composite of retrieval, citation coverage and completeness     | Implemented; weights untuned                     |
| 9. Golden set (part 1)      | `eval/golden.yaml`: 53 questions with reference answers        | Partly done; needs your questions                |
| 12. API                     | FastAPI service, `rag ask --json`; no tests yet, by choice     | Implemented; manual check pending                |
| 13. Dashboard               | Dropped: the judge suite and `--debug` cover it                | Dropped                                          |
| 10. Retrieval tuning        | Section cap (`max_per_section`) and `--retrieval-only`         | Built; sweep, diagnose and stage timings removed |

The pending Task 3 check is a run of three questions (a direct lookup, an exact config key and one the documents can't answer) against an up-to-date index.

**One change from the original plan:** the project uses Gemini instead of OpenAI, through Gemini's OpenAI-compatible endpoint. It still uses the `openai` package.

## Quickstart

Requires Python 3.11 or later. Run these in a virtual environment, from the repo root.

```sh
make install
cp .env.example .env    # then set GEMINI_KEY in .env
make ingest             # rebuilds all three collections
make ask Q="What HTTP status code does a RedirectResponse use by default?"
make test               # needs no API key
make lint
```

The first question downloads the reranker model (about 90 MB).

**Docker (API only):**

```sh
docker build -t rag-hybrid .
docker run -p 8000:8000 -e GEMINI_KEY=... \
  -v rag-chroma:/app/data/chroma -v rag-cache:/app/data/cache rag-hybrid
```

The image holds the corpus and the reranker, but not the index: ingest once with `docker exec <container> rag ingest --strategy headers` (and the other strategies), or upload files through `/v1/ingest`. The volumes keep the index and the embedding cache between runs.

| Command                                                      | What it does                                                           |
| ------------------------------------------------------------ | ---------------------------------------------------------------------- |
| `rag ingest [--strategy fixed\|headers\|semantic] [--reset]` | Indexes the files in `data/docs/`                                      |
| `rag ask "..."`                                              | Prints an answer, its sources and a confidence value                   |
| `rag ask "..." --retrieve-only`                              | Shows the retrieved chunks without calling the LLM                     |
| `rag ask "..." --debug`                                      | Also shows how each retrieval step ranked the chunks                   |
| `rag ask "..." --mode hybrid\|dense\|sparse`                 | Chooses the retrieval mode                                             |
| `rag ask "..." --strategy fixed\|headers\|semantic`          | Chooses which collection to search                                     |
| `rag ask "..." --no-rerank`                                  | Skips the reranker model; no retrieval confidence                      |
| `rag eval --retrieval-only`                                  | Scores retrieval on the 15 questions; no LLM calls                     |
| `rag eval`                                                   | Also runs the end-to-end pass (about 15 LLM calls)                     |
| `rag ask "..." --json`                                       | Prints the answer as JSON (same format as the API)                     |
| `make api`                                                   | Starts the API on port 8000; OpenAPI docs at `/docs`                   |
| `rag eval --suite golden --limit 10`                         | Runs 10 questions spread over the types, to stay under API rate limits |
| `rag eval --validate`                                        | Checks both question files against the documents                       |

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
    G -- yes --> L[LLM] --> C[Citation check<br/>and confidence score<br/>no LLM] --> A[Cited answer,<br/>cited sources,<br/>warnings]
```

This is the default `hybrid` path. `dense` and `sparse` modes use one search and skip fusion.

| Folder              | Contents                                              |
| ------------------- | ----------------------------------------------------- |
| `src/rag/ingest/`   | Loaders, chunkers, dedup, embeddings, indexing        |
| `src/rag/retrieve/` | Dense search, BM25, fusion, reranking, pipeline       |
| `src/rag/generate/` | Prompt, LLM call, confidence gate and answer assembly |

`src/rag/config.py`, `models.py` and `cli.py` hold the settings, shared data models and command line.

## What's built

### Setup (Task 0)

The project is an installable package with a `rag` command. Settings load into frozen dataclasses, and missing, unknown or mistyped config keys are rejected. The API key is read from the environment or `.env` and is left out of printed config. It is only required when a command calls the API.

### Ingestion (Task 1)

- **Loading:** reads `.md` and `.pdf` files, PDFs page by page. These are the only supported file types: HTML, plain text and the rest are logged and skipped, as are unreadable files and PDFs with no text.
- **Chunking:** sizes are in characters. `fixed` is the baseline: a plain sliding window (`CharacterTextSplitter` with an empty separator), so it cuts through words and code on purpose. `headers` splits Markdown on `#`, `##` and `###` with `ExperimentalMarkdownSyntaxTextSplitter` (pinned, because the class is experimental), joins the pieces of one section back together so a code block stays with its explanation, and splits long sections with `RecursiveCharacterTextSplitter`. The header line stays in the chunk, and `section` is the header path. Indentation is kept, so code and YAML examples stay intact. If that splitter loses text (an unclosed code fence makes it drop the rest of the file), the file is split without headers and a warning is logged. A code block longer than `chunk_size` is cut with no fence repair.
- **Dedup:** drops chunks whose text matches an earlier one, ignoring case and whitespace.
- **Embeddings:** `OpenAIEmbeddings` sends batches of `embedding.batch_size` texts and retries temporary errors up to 6 times, as the server's `Retry-After` asks. In front of it, an SQLite cache keyed by model and exact text serves unchanged text, and each batch is cached as it arrives, so a failed ingest resumes where it stopped.
- **Indexing:** each strategy has its own Chroma collection (`chunks_fixed`, `chunks_headers`, `chunks_semantic`). Chunk IDs come from the strategy, file and position, so re-ingesting unchanged files gives the same IDs.

After every `rag ingest`, the collection holds exactly that run's chunks: records of deleted files, and of chunks that no longer exist, are removed (the summary prints how many). `--reset` additionally recreates the collection from scratch. If `data/docs/` has nothing to load, ingest stops with an error and leaves the index unchanged. Symlinks that point outside `data/docs/` are skipped. Each embedding request times out after `embedding.request_timeout` (60 s) and is then retried.

### Chunking and dedup upgrades (Task 7)

- **Semantic chunking:** `semantic` uses LangChain's `SemanticChunker` (`langchain-experimental`, pinned to an exact version). It embeds each sentence with its neighbours and splits where the distance between neighbours is above the `chunking.semantic_breakpoint_percentile` (95) of the document. Embeddings go through the SQLite cache, so a second ingest makes no API calls.
- **Details:** fenced code blocks are swapped for a placeholder before chunking, so code is never cut at its periods. Chunks shorter than `chunking.semantic_min_chars` (200) join a neighbour, and chunks longer than `chunk_size` are split again. Chunks keep the original newlines and indentation. A Markdown chunk's `section` is the header path in force where its content starts, and a PDF chunk keeps its page number.
- **Near-duplicates:** after the exact-hash check, a chunk is dropped if its embedding has a cosine similarity above `dedup.near_dup_threshold` (0.95) with a chunk already kept. The first one stays, and each drop logs both chunk IDs and the similarity. This applies to every strategy. `rag ingest` prints the number dropped and the minimum, average and maximum chunk length.
- **Eval:** `rag eval` now has 18 retrieval rows (3 strategies × 3 modes × reranker on/off), so run `make ingest` first.
- **Not done:** the plan's processed copies (`data/processed/`) were left out. Re-chunking still re-parses the raw files.

### Citation check (Task 8)

After the LLM replies, `generate/citations.py` checks the answer without another LLM call. It reads `[n]`, `[n][m]` and `[n, m]`, and ignores anything inside fenced or inline code.

- **Out-of-range numbers** (not in `1..n` for the `n` blocks sent) are removed from the text, with a warning. `[1, 9]` becomes `[1]`.
- **No valid citation:** a warning, and `confidence` is halved.
- **Uncited sentences:** otherwise, one warning with the number of sentences that cite nothing.
- **Output:** `Answer.citations` lists the cited blocks and `Answer.warnings` the problems. `rag ask` prints warnings, then `Sources:` with only the cited blocks and `Also retrieved:` with the rest, all keeping their original `[n]`. A refusal lists its places to check under `Sources:`.
- **Eval:** the end-to-end pass records the warnings of each question, counts the answers that have any, and shows them in the results table.

### Confidence scorer (brief phase 3.3)

Every real answer gets three scores between 0 and 1, and `Answer.confidence` is their weighted average. None of them calls an LLM.

- **Retrieval:** the reranker's top score after the sigmoid, as before.
- **Citation coverage:** the share of sentences that carry a valid `[n]`, after out-of-range citations are removed.
- **Completeness:** the question is split into parts at `?`, `;`, commas and "and"/"also". A part is covered if the answer mentions at least `confidence.min_term_overlap` (0.5) of its key terms. Identifiers such as `max_retries` count whole, and stopwords and citation numbers don't count. Completeness is the share of parts covered.
- **Composite:** weights are `confidence.weight_*` in `config.yaml` (0.5, 0.3, 0.2) and are relative, so they need not sum to 1.

`rag ask` prints `confidence: 0.75 (retrieval 0.90, citations 1.00, completeness 0.00)`, and `Answer.confidence_breakdown` holds the same numbers. A refusal keeps only the retrieval score. The composite replaces Task 8's "halve the confidence when nothing is cited", since zero citation coverage already lowers it. The gate and the eval's `min_confidence` suggestion still use the retrieval score, because the other two scores don't exist before the LLM call; the eval table adds a `composite` column.

### Structured refusal (Task 11, part 2)

A refusal now says what it found, what is missing and where to look. `Answer.refusal` holds `{"found": [...], "missing": [...], "check_manually": [file names]}`.

- **From the LLM:** the prompt asks for this JSON when the context isn't enough. `generate/refusal.py` accepts it bare or in a code fence. `check_manually` is cut to files that were in the context, and falls back to the closest places if none are. `Answer.text` is the standard `I don't know based on the provided documents.`
- **From the gate:** it makes no LLM call, so `found` and `missing` are empty and `check_manually` lists the closest files.
- **Fallback:** a reply that isn't valid refusal JSON but starts with `I don't know` is still a refusal, with `refusal` set to `None`. A reply that is neither is treated as an ordinary answer.
- **Output:** `rag ask` prints `Found:`, `Missing:` and `Check manually:`, leaving out empty lists. Each file is shown with the places in it that were retrieved. A refusal without this structure still lists its sources under `Sources:`.

### Golden set (Task 9, part 1)

[`eval/golden.yaml`](eval/golden.yaml) is the larger evaluation set. It holds the 15 original questions, unchanged, and 19 drafted ones. Every question has a `reference_answer`.

| Type            | Now | Target | Written by                              |
| --------------- | --- | ------ | --------------------------------------- |
| `lookup`        | 20  | ~20    | drafted by the agent, needs your review |
| `keyword`       | 10  | ~10    | drafted by the agent, needs your review |
| `multi_section` | 2   | 2      | original                                |
| `multi_hop`     | 0   | ~8     | you                                     |
| `unanswerable`  | 2   | ~8     | you (include near misses)               |
| `ambiguous`     | 0   | ~5     | you                                     |

- **Splits:** 7 of the 34 questions are `dev` (about 20%), spread across the types that have enough questions. Tuning in Tasks 10 and 11 should use `dev` only, and results should be reported on `test`.
- **New types:** `multi_hop` needs evidence from at least 2 different files. `ambiguous` needs evidence and states the expected behaviour in its `reference_answer`.
- **Validation:** `rag eval --validate` checks both files. For the golden set it also checks that every phrase is in its file, that each question has a reference answer, and that the 15 originals are unchanged.
- **Keyword questions:** the drafted ones use identifiers that appear in several files (`StreamingResponse`, `media_type`, `jsonable_encoder`, `status_code`, `response_class`), so BM25 has to pick the right one. The relevance rule counts only the one labelled file, so a chunk from another file that also answers the question is scored as a miss.
- **Not yet used:** `rag eval` still scores `questions.yaml`. The golden set is run by the Task 9 suite, which isn't built yet.

### Retrieval (Task 2)

- **Dense:** cosine similarity search in Chroma.
- **Sparse:** BM25, built in memory from the Chroma collection. The tokenizer keeps identifiers such as `max_retries`, `server.port` and `ERR-429` whole.
- **Fusion:** weighted reciprocal rank fusion (RRF). Ties go to the better dense rank.
- **Reranking:** `ms-marco-MiniLM-L-6-v2` rescores the candidates and keeps the top 5. A sigmoid puts its scores between 0 and 1, and the top score is the confidence. The model version is pinned with `reranker.revision`, so a new upload can't shift the scores `min_confidence` was tuned on.
- **`--no-rerank`** (or `retrieval.use_reranker: false`) doesn't load the model at all, so it needs no download and its eval rows measure retrieval without the model. There is then no retrieval confidence: the gate refuses only when nothing is retrieved, the answer carries a warning saying so, and the composite confidence leaves retrieval out.

The reranker runs on the CPU in float32. On the arm64 Mac used for development (macOS 13.7), float32 returned only NaN, so when that happens the model switches to float64 for the rest of the process, with a warning. float64 gives correct scores but is about 3x slower.

### Generation (Task 3)

1. **Gate:** if confidence is below `reranker.min_confidence`, or nothing is retrieved, the LLM isn't called. The reply is `I don't know based on the provided documents.` with up to 3 places to check.
2. **Prompt:** the retrieved chunks are numbered from `[1]`, each labelled with its file and section or page and wrapped in `<block id="n">` … `</block>`. Any `<block` or `</block` inside a chunk is escaped, so a document can't fake a block of its own. The system prompt tells the model to use only these blocks, to treat their text as material rather than instructions, to cite them, copy identifiers exactly and answer in at most 6 sentences.
3. **LLM call:** one `ChatOpenAI` request (`langchain-openai`, pointed at the provider's OpenAI-compatible endpoint) at temperature 0, with `max_tokens` sent in `extra_body` because not every provider accepts `max_completion_tokens`. Each attempt times out after `generation.request_timeout` (60 s). Connection, timeout, rate-limit and server errors are retried once by the SDK, which honours the server's `Retry-After`; other API errors aren't retried. The API service answers 503 for an exhausted rate limit and 504 for a timeout. Cohere accepts only `omit`, `none` and `high` as `reasoning_effort`, and the config rejects other values for it. A reply that stopped for any reason other than finishing (the token limit, or the provider's safety or recitation filter) is an error, never an answer.
4. **Status:** a reply starting with `I don't know` (in any case, with a straight or curly apostrophe) is marked `insufficient_context`; any other reply is `answered`.
5. **Output:** the answer, the sources and the confidence. When the LLM is called, every chunk sent to it is listed, whether or not the answer cites it.

Example output from a development run:

```
A `RedirectResponse` uses a 307 status code (Temporary Redirect) by default [1].

Sources:
[1] custom-response.md › Custom Response - HTML, Stream, File, others > Available responses > `RedirectResponse`
[2] additional-status-codes.md › Additional Status Codes
[3] additional-status-codes.md › Additional Status Codes > Additional status codes
[4] custom-response.md › Custom Response - HTML, Stream, File, others > Default response class
[5] additional-responses.md › Additional Responses in OpenAPI > Combining information

confidence: 1.00
```

### Evaluation (Task 4)

- **Questions:** [`eval/questions.yaml`](eval/questions.yaml) has 15 hand-labelled questions: 6 `lookup`, 5 `keyword`, 2 `multi_section` and 2 `unanswerable`. Each answerable question lists evidence as a source file plus a short phrase from it. A retrieved chunk is relevant if its source matches and its text contains the phrase, so one set of labels scores every chunking strategy. `rag eval --validate` fails if a phrase isn't in its file.
- **Retrieval matrix:** 3 strategies × 3 modes × reranker on/off, scored with hit@5 and MRR@5 on the 13 answerable questions. A `multi_section` question is a hit only if all its evidence is in the top 5, and its reciprocal rank uses the rank by which all of it has been seen.
- **End-to-end pass:** all 15 questions go through `answer()` with the default config. It counts correct refusals, false refusals and answers with no `[n]` citation. It also suggests a `min_confidence` from the confidence of the answerable and unanswerable questions. You update `config.yaml` by hand.
- **Output:** each run writes `eval/results/<timestamp>.md` and `.json` (git-ignored) and prints the Markdown.

### Retrieval tuning (Task 10)

- **Why the fusion weights barely matter:** the reranker re-scores every candidate it is given and ignores the fused order. So `weight_dense` only changes the result when the reranker sees fewer candidates than the two searches return together (`rerank_candidates < k_dense + k_sparse`): the weights then decide which candidates are cut. With the defaults (10 + 10 candidates, `rerank_candidates: 20`), hybrid with reranking means "rerank the union of both lists", and the weights do nothing.
- **Section cap:** `retrieval.max_per_section` (default `0`, off) keeps at most that many final chunks from one file section, or one PDF page for chunks without a section. Chunks with neither (all `fixed` Markdown chunks) are not capped, so the cap never becomes a per-file limit. It is applied after reranking the whole pool and before the cut to `final_k`, so it doesn't return fewer chunks than `final_k` when there are enough sections.
- **Suite options:** `--limit N` runs a sample of N questions spread over the types. `--retrieval-only` skips the answers and the judge.
- **Judge model:** the judge runs on Cohere (`judge.model`, `COHERE_KEY`), a different provider from the Gemini generator. This reduces self-preference, the tendency of a model to rate its own answers higher, and keeps judge calls off the generator's quota. Its cost is a second API key. The judge is still an LLM that nobody has checked against hand scores, so read its numbers as a guide, not as ground truth.

### Tracing (Task 6)

Tracing is optional. Without Langfuse keys, nothing is sent, nothing connects to Langfuse and `rag ask` prints the same output as before.

**Turn it on:**

1. Create a free project on [Langfuse Cloud](https://cloud.langfuse.com) (the Hobby plan is enough) and copy its API keys.
2. Set them in `.env`: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`. Use the base URL of your Langfuse region, for example `https://cloud.langfuse.com`.
3. Run `rag ask "..." --debug`. The last line is the link to the trace.

`tracing.enabled` in `config.yaml` is `auto` by default, which means on when both keys are set. `false` turns it off even with keys, and `true` fails with an error if a key is missing. `tracing.chunk_text_chars` sets how much of each chunk's text is sent. `0` sends only IDs, sources, ranks and scores.

**What a trace holds:**

- One trace per `rag ask`, per API `/v1/ask` request and per eval question. The root span is `ask`. Under it are one `retrieve` span, with the question, chunk IDs, sources, ranks, scores and confidence, and one generation for each model call: the answer and, with `--verify`, each judge call. The root span's output is the answer, status, confidence and sources. With `--retrieve-only` the trace is the `retrieve` span alone.
- Each generation shows the model, prompt, reply, input and output tokens and latency. They come from LangChain's Langfuse `CallbackHandler`, a new one for each call.
- The API reads the trace ID from the request's root span, so parallel requests get their own traces.
- A Langfuse outage is logged and never fails or delays a request.
- LangSmith is turned off at startup (`LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2` and two similar variables are set to `false`), so LangChain never sends prompts or document text to it, whatever the environment says.
- Metadata: the config hash and the git commit. Tags are `cli` or `eval`. An eval run uses its start time (also the name of its result files) as the Langfuse session ID, and each trace carries its question ID.
- Traces are flushed before the command exits, including after an error.

[Screenshot of one trace: add after the first run with keys.]

**Cost.** Token counts and latency show up with no extra setup. Cost shows up only if Langfuse has a price for the model. If a trace shows tokens but no cost, add a model definition in Langfuse under Project settings > Models > Add model definition:

| Field         | Value                                                                        |
| ------------- | ---------------------------------------------------------------------------- |
| Model name    | `gemini-3.5-flash-lite` (the value of `generation.model`)                    |
| Match pattern | `(?i)^gemini-3\.5-flash-lite$` (it must match that exact string)             |
| Input price   | `0.00` USD per 1M tokens (placeholder: the free tier is not billed)          |
| Output price  | `0.00` USD per 1M tokens (placeholder; thinking tokens are priced as output) |
| Tokenizer     | None. The API reports its own token counts                                   |

Replace the placeholders with the prices on Google's pricing page if you move to a paid tier. A new definition applies only to traces created after it. If you change `generation.model`, update the match pattern too.

**Token check:** the current config uses `generation.reasoning_effort: low` with `generation.max_tokens: 600`. An earlier manual call showed about 440 hidden thinking tokens on a 36-token answer, which is why `max_tokens` can run out. On a 5-question golden sample (`rag eval --suite golden --limit 5`), `none` made the answers worse than `low` (one false refusal and a lower correctness score), so `low` stays. The generations in a trace show the output tokens, and any reasoning tokens the API reports, so check them there if answers get cut off. The judge has its own limit, `judge.max_tokens: 4000`: at 1500 the judge's reply was cut off on some questions, and the error message names `generation.max_tokens` even then.

## Design decisions

- **Hybrid search:** dense search can miss exact identifiers, while BM25 can miss paraphrases. Using both covers each one's weak spot.
- **RRF instead of score normalization:** BM25 and cosine scores are on different scales. RRF only uses ranks, so the scores don't need to be made comparable.
- **Weights 0.7 / 0.3 and `rrf_k = 60`:** these favor dense search while letting keyword matches affect the ranking. They are starting values and haven't been tuned.
- **Chunk size 800, overlap 120 (characters):** the aim is chunks that are small enough to be specific, with some context carried across splits. These are also untuned.
- **Header path in the indexed text:** both searches index `source | section` along with the chunk text, so headings add keywords and meaning. The LLM receives the raw text, with the file and section in the block's label.
- **BM25 rebuilt from Chroma:** Chroma is the only stored index, so dense and sparse search can't drift apart.
- **Sigmoid confidence and an early gate:** the sigmoid gives one 0–1 scale for the threshold. It is not a calibrated probability. Checking it before the LLM call avoids paying for a request when retrieval is weak. The 0.30 threshold is untuned.
- **Minimal generation:** one prompt, one LLM call and one gate keep this version easy to test. The citation check (Task 8) runs after the LLM call.

## Testing

Tests cover ingestion, retrieval, generation, configuration and the CLI. They use fakes for the embedding, chat and reranker models, and the chat and embedding clients are also run for real against a fake HTTP server (`httpx.MockTransport`), so they need no API key. Tracing is tested with an in-memory span exporter. The latest development run had 482 passing tests and a clean lint check on Python 3.13.3; Python 3.11 hasn't been tested.

## Results

Retrieval only, from `rag eval --retrieval-only` (13 answerable questions, so one question is about 8 points of hit@5; small differences are noise). The end-to-end pass hasn't been run yet, so `min_confidence` is still untuned.

| strategy | mode   | reranker | hit@5 | MRR@5 |
| -------- | ------ | -------- | ----- | ----- |
| fixed    | hybrid | on       | 0.85  | 0.63  |
| fixed    | hybrid | off      | 0.85  | 0.63  |
| fixed    | dense  | on       | 0.77  | 0.62  |
| fixed    | dense  | off      | 0.85  | 0.64  |
| fixed    | sparse | on       | 0.92  | 0.66  |
| fixed    | sparse | off      | 0.77  | 0.50  |
| headers  | hybrid | on       | 0.85  | 0.73  |
| headers  | hybrid | off      | 0.85  | 0.65  |
| headers  | dense  | on       | 0.85  | 0.73  |
| headers  | dense  | off      | 0.85  | 0.67  |
| headers  | sparse | on       | 0.85  | 0.73  |
| headers  | sparse | off      | 0.77  | 0.48  |

What the numbers show:

- **Reranking** raises MRR in every pair except `fixed` + `hybrid` (a tie) and `fixed` + `dense`, where MRR is about the same and hit@5 drops. The gain is largest for sparse search (0.48 to 0.73 with `headers`).
- **Hybrid** does not beat dense or sparse search on this corpus, and I haven't shown the expected advantage on `keyword` questions. The corpus is small (154 and 189 chunks) and the keyword questions are easy.
- **`headers` vs `fixed`:** `headers` has the higher MRR when the reranker is on (0.73 against 0.62–0.66), and a steadier hit@5 (0.85 in every mode, while `fixed` ranges from 0.77 to 0.92).
- **`multi_section`** questions mostly fail. For both, the first evidence item is found at rank 3 and the second isn't in the top 5.

### Chunking strategies on the golden set

All three strategies were run on the 53-question golden set (45 answerable), retrieval only, with hybrid search, the reranker on and `final_k: 5`. Only `chunking.strategy` changes between runs (`rag eval --suite golden --strategy <name> --retrieval-only`).

- **hit@5:** all of a question's evidence is in the top 5.
- **recall@5:** the share of evidence items found, so partial credit.
- **precision@5:** the share of the 5 chunks that match an evidence item.
- **MRR@5:** the reciprocal rank at which all evidence has been seen.

| strategy | hit@5    | recall@5 | precision@5 | MRR@5    | top-5 size (chars) |
| -------- | -------- | -------- | ----------- | -------- | ------------------ |
| fixed    | **0.84** | **0.89** | **0.24**    | 0.61     | 3,960              |
| headers  | 0.78     | 0.87     | 0.22        | **0.63** | 2,930              |
| semantic | 0.76     | 0.84     | 0.21        | 0.57     | 3,410              |

| type (n)          | hit@5 fixed / headers / semantic | MRR@5 fixed / headers / semantic |
| ----------------- | -------------------------------- | -------------------------------- |
| lookup (20)       | 1.00 / 0.95 / 0.95               | 0.79 / **0.86** / 0.76           |
| keyword (10)      | 0.90 / **1.00** / 0.90           | 0.85 / **0.90** / 0.83           |
| multi_hop (8)     | **0.75** / 0.50 / 0.50           | **0.29** / 0.22 / 0.17           |
| ambiguous (5)     | 0.40 / 0.40 / 0.40               | 0.17 / 0.11 / 0.17               |
| multi_section (2) | 0.50 / 0.00 / 0.00               | 0.10 / 0.00 / 0.00               |

- **Fixed finds the most evidence, and headers ranks it best.** On single-fact questions (lookup and keyword, 30 questions) the strategies are within one question of each other on hit@5. Headers puts the answer higher (MRR 0.86 against 0.79 on lookup) and sends about 25% less text to the LLM.
- **Why headers ranks higher: one chunk, one topic.** A headers chunk covers one section, so everything in it is about the same thing, and the reranker scores it cleanly. A fixed window cuts across sections and carries unrelated neighbouring text, which dilutes its score. In 4 lookup questions (q01, q22, q26, q28) headers ranks the evidence first and fixed ranks it second.
- **Why headers wins on keywords: the heading is indexed.** Before BM25 indexing and embedding, each chunk gets `file | header path` in front of its text, and only headers chunks have a header path. Exact identifiers usually appear in a heading as well as in the text under it, so a headers chunk matches the term twice in the same place. Headers finds 10 of 10 keyword questions (MRR 0.90). q07 is found only by headers.
- **The hit@5 gap is mostly the all-or-nothing rule.** Fixed's lead of 3 questions comes from multi-file questions (q12, q36, q42), and headers finds one of the two evidence items in each. Recall separates the two strategies by only 0.02. In each of these questions, chunks from one file fill most of the top 5 and push out the second file's evidence. Two explanations were tested and rejected:
  - **Fixed windows spanning section boundaries.** A smoke test suggested this, but all three questions need evidence from two different _files_, and no chunk spans two files.
  - **Crowding by one section.** `max_per_section: 1` made no difference (hit@5 0.78, MRR@5 0.63), because the crowding chunks come from different sections of the same file.
- **Precision is close to its ceiling.** Most questions have one evidence phrase and retrieval always returns 5 chunks, so about 0.20 is the expected value. Fixed's slight edge comes partly from overlapping windows that repeat the same phrase. Use precision to compare strategies, not as an absolute score.
- **Semantic chunking is last on every metric.** It also adds embedding cost at ingest and an experimental dependency, so it stays only as a baseline.

**Full run** End-to-end run confirmed two strengths of header-based chunking: it ranks answers higher, and it handles exact-term questions best. It is also the only strategy to find all 10 keyword questions (MRR 0.90).

**Caveats.** The gaps are 1–4 questions out of 45, which is consistent in direction but not statistically significant. Relevance means the labelled file plus the exact labelled phrase, so a chunk that answers the question in other words counts as a miss. That lowers recall and precision for every strategy alike. q12 is labelled `multi_section`, but its evidence spans two files.

## Limitations

- **BM25 is ASCII-only:** the tokenizer keeps only `a-z`, `0-9` and `_` (plus `.` and `-` inside identifiers), so words with other letters, such as "café" or any Cyrillic text, are invisible to keyword search. Dense search still sees them.
- **Questions are cached:** each question's embedding is stored in `data/cache/` with the chunks', so repeated eval runs don't pay for it again. A future API should create its `Retriever` with `cache_questions=False`, so users' questions aren't kept on disk.
- **PDF structure:** PDFs have no reliable headers, so the `headers` strategy splits them recursively page by page, with no section path.
- **Duplicates:** exact duplicates are chunks with the same text after lowercasing and collapsing whitespace. Near-duplicates use a 0.95 cosine threshold on embeddings that include the source and section, which is untuned. Dedup only compares chunks within one ingest run.
- **Semantic chunking:** `langchain-experimental` is unmaintained, so it is pinned to 0.4.2. It also pulls in the archived `langchain-community`, from which it uses one maths helper. Copying that splitter into the repo would remove both packages; it is left as a follow-up. Text without sentence punctuation (tables, lists) comes out as long chunks that are split by size. The semantic strategy has not been evaluated yet.
- **Refusal JSON:** the `found` and `missing` lists are the model's own words, so they can be wrong or vague. Only the file names are checked, against the context. A broken JSON reply that doesn't start with `I don't know` is shown as an answer, with a no-citation warning.
- **Confidence weights and completeness:** the weights (0.5, 0.3, 0.2) are guesses, not tuned on labelled answers, which needs the Task 9 golden set. Completeness is keyword overlap, so it checks that each part of the question is mentioned, not that it is answered correctly, and a correct answer that paraphrases the question scores low.
- **Citations:** the check is deterministic, so it can't tell whether a cited block supports its sentence. Sentences are split with a simple regex, so an abbreviation such as "e.g." ends one, and a sentence with no letters or digits is not counted. A refusal is not checked.
- **Refusal detection:** the status depends on the reply starting with exactly `I don't know`.
- **Token limit:** Gemini spends hidden "thinking" tokens, which count towards `max_tokens`. The config uses `reasoning_effort: low` with `generation.max_tokens: 600` for the answer, and `judge.max_tokens: 4000` for the judge, whose reply was cut off at 1500. `generation.reasoning_effort: none` turns thinking off (`minimal` is rejected by the endpoint) but gave worse answers on a small sample. An empty reply, or one cut off at the limit, is an error with a warning and is never shown as an answer. The error text always says `generation.max_tokens`, also when the judge's reply was the one cut off.
- **Small evaluation set:** 15 questions, 13 of them scored for retrieval, written by one person from the same documents they test. The `unanswerable` questions are only 2, and one (GraphQL) scored a retrieval confidence of 0.56 in a quick check, above the 0.30 gate.
- **Tracing sends data out:** with keys set, questions, answers and the first `tracing.chunk_text_chars` characters of each chunk go to Langfuse Cloud. Set it to `0` to keep chunk text out.
- **One provider:** only Gemini is supported. Development used a free-tier key, whose rate limits can slow ingestion.

## Next steps

First, finish the current plan:

1. Run `make ingest` to build `chunks_semantic` (it embeds every sentence once; later runs use the cache), then do the Task 3 manual check.
2. Run `rag eval` (now 18 retrieval rows) for the end-to-end pass, update `min_confidence` in `config.yaml` and add the results here, including the `semantic` rows.

Left out of the minimal generation step:

- Using an LLM judge to check that each citation supports its sentence
- `--json` output
- A structured refusal format

Later phases:

- Semantic chunking
- Near-duplicate removal
- A composite confidence score
- A set of 50 or more reference questions, with faithfulness metrics
- A FastAPI service and Docker setup (no dashboard: the judge suite and `--debug` cover it)
