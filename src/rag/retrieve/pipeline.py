"""The retrieval pipeline: dense and/or sparse search, fusion, then reranking."""

import threading
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from chromadb.api.models.Collection import Collection

from rag import tracing
from rag.config import MODES, STRATEGIES, Config, RetrievalConfig
from rag.ingest.embed import Embedder
from rag.ingest.index import open_client, open_collection
from rag.models import Chunk, ScoredChunk
from rag.retrieve.dense import dense_search
from rag.retrieve.fusion import weighted_rrf
from rag.retrieve.rerank import rerank as rerank_chunks
from rag.retrieve.sparse import SparseIndex


@dataclass
class RetrievalResult:
    """The top `final_k` chunks, best first, and a confidence from 0 to 1.

    Each chunk's `score` is the one that set the order: the reranker's if it ran,
    otherwise the RRF score (hybrid) or the dense or sparse score.

    The confidence is the reranker's score for the top chunk, so it is `None` when
    reranking is off: no other score is on a scale that `min_confidence` can apply to.

    The other fields show how the result was reached, for the eval:

    - `timings`: seconds per stage for this call: `embed` (the question), `dense` (the
      Chroma query), `sparse`, `fusion` and `rerank`. Only the stages that ran are present.
    - `candidates`: the list that went to the reranker, before it was cut to
      `rerank_candidates`: the fused list in hybrid mode, otherwise the one search's list.
    - `reranked`: the whole reranked pool, in the reranker's order, before the section cap
      and the cut to `final_k`. `None` when reranking is off.
    """

    chunks: list[ScoredChunk]
    confidence: float | None
    timings: dict[str, float] = field(default_factory=dict)
    candidates: list[ScoredChunk] = field(default_factory=list)
    reranked: list[ScoredChunk] | None = None


class Retriever:
    """Retrieves chunks for questions, reusing what is costly to set up.

    Each collection is opened, and its BM25 index built, the first time it is needed and
    then kept. After re-ingesting a strategy, call `refresh(strategy)`. One instance can
    be shared between threads. Use as a context manager, or call `close()`.

    `cache_questions=False` keeps questions out of the on-disk embedding cache, for a
    service whose users' questions shouldn't be stored, and for timing real embedding
    calls. The CLI and most of the eval keep the default, so repeated eval runs don't pay
    to embed the same questions again.

    `rerank_cache` is passed to `rerank` (see there). Only the sweep uses it, and a
    retriever that has one must not be shared between threads.
    """

    def __init__(
        self,
        config: Config,
        embedder: Embedder | None = None,
        cache_questions: bool = True,
        rerank_cache: dict[tuple[str, str], float] | None = None,
    ) -> None:
        self.config = config
        # Close only an embedder made here; one passed in belongs to the caller.
        self._owns_embedder = embedder is None
        self._embedder = embedder or Embedder.from_config(config)
        self._cache_questions = cache_questions
        self._client = open_client(config.paths.chroma_dir)
        self._collections: dict[str, Collection] = {}
        self._sparse: dict[str, SparseIndex] = {}
        self._lock = threading.Lock()
        self._rerank_cache = rerank_cache

    def __enter__(self) -> "Retriever":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_embedder:
            self._embedder.close()

    def refresh(self, strategy: str) -> None:
        """Forget a strategy's collection and BM25 index, so the next search reloads them."""
        with self._lock:
            self._collections.pop(strategy, None)
            self._sparse.pop(strategy, None)

    @tracing.observe("retrieve")
    def retrieve(
        self,
        question: str,
        mode: str,
        strategy: str,
        rerank: bool | None = None,
        settings: RetrievalConfig | None = None,
    ) -> RetrievalResult:
        """Return the best chunks for `question`. `rerank=None` follows the settings.

        `dense` and `sparse` use that one list as it is; `hybrid` fuses both. Sparse mode
        embeds nothing, so it makes no API calls. With reranking off, the reranker model
        is not loaded at all, and the confidence is `None`.

        `settings` replaces `config.retrieval` for this call only (the sweep tries many);
        its `mode` is ignored in favour of the `mode` argument. With `max_per_section` set,
        the cap is applied after reranking the whole pool and before the cut to `final_k`.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, not {strategy!r}")
        settings = settings or self.config.retrieval
        if rerank is None:
            rerank = settings.use_reranker

        with tracing.trace_metadata():
            tracing.record(
                input={
                    "question": question,
                    "mode": mode,
                    "strategy": strategy,
                    "final_k": settings.final_k,
                    "rerank": rerank,
                }
            )
            timings: dict[str, float] = {}
            candidates = self._candidates(question, mode, strategy, settings, timings)
            cap = settings.max_per_section
            if rerank:
                start = time.perf_counter()
                reranked = rerank_chunks(
                    question,
                    candidates,
                    self.config.reranker.model,
                    self.config.reranker.revision,
                    max_candidates=settings.rerank_candidates,
                    # Keep the whole pool: the cap must not leave fewer than final_k, and
                    # the eval wants the reranker's full order. The scores are paid for anyway.
                    final_k=settings.rerank_candidates,
                    cache=self._rerank_cache,
                )
                timings["rerank"] = time.perf_counter() - start
                chunks = cap_per_section(reranked, cap)[: settings.final_k]
                confidence = chunks[0].score if chunks else 0.0
                final = RetrievalResult(chunks, confidence, timings, candidates, reranked)
            else:
                chunks = cap_per_section(candidates, cap)[: settings.final_k]
                final = RetrievalResult(chunks, None, timings, candidates)
            tracing.record(
                output={
                    "chunks": tracing.chunk_summaries(final.chunks),
                    "confidence": final.confidence,
                }
            )
            return final

    def _candidates(
        self,
        question: str,
        mode: str,
        strategy: str,
        settings: RetrievalConfig,
        timings: dict[str, float],
    ) -> list[ScoredChunk]:
        """The ordered list that goes to the reranker. Fills in each stage's time."""
        collection = self._collection(strategy)
        dense: list[ScoredChunk] = []
        sparse: list[ScoredChunk] = []
        if mode != "sparse":
            dense = dense_search(
                question,
                collection,
                self._embedder,
                settings.k_dense,
                self._cache_questions,
                timings=timings,
            )
        if mode != "dense":
            index = self._sparse_index(strategy)  # built before the clock starts
            start = time.perf_counter()
            sparse = index.search(question, settings.k_sparse)
            timings["sparse"] = time.perf_counter() - start
        if mode == "dense":
            return dense
        if mode == "sparse":
            return sparse
        start = time.perf_counter()
        fused = _fuse(
            dense,
            sparse,
            weights={"dense": settings.weight_dense, "sparse": settings.weight_sparse},
            k=settings.rrf_k,
        )
        timings["fusion"] = time.perf_counter() - start
        return fused

    def _collection(self, strategy: str) -> Collection:
        with self._lock:
            if strategy not in self._collections:
                self._collections[strategy] = open_collection(self._client, strategy)
            return self._collections[strategy]

    def _sparse_index(self, strategy: str) -> SparseIndex:
        collection = self._collection(strategy)
        # Held while building, so requests that arrive together build the index once.
        with self._lock:
            if strategy not in self._sparse:
                self._sparse[strategy] = SparseIndex.from_collection(collection)
            return self._sparse[strategy]


@tracing.observe("fusion")
def _fuse(
    dense: Sequence[ScoredChunk],
    sparse: Sequence[ScoredChunk],
    weights: dict[str, float],
    k: int,
) -> list[ScoredChunk]:
    """Fuse the two lists, keeping each chunk's rank from both and adding its RRF score."""
    tracing.record(input={"weights": weights, "rrf_k": k})
    chunks = {}
    ranks: dict[str, dict[str, float]] = {}
    for result in [*dense, *sparse]:
        # Dense results come straight from Chroma, so their copy wins over the BM25 one.
        chunks.setdefault(result.chunk.id, result.chunk)
        ranks.setdefault(result.chunk.id, {}).update(result.ranks)

    fused = weighted_rrf(
        {
            "dense": [result.chunk.id for result in dense],
            "sparse": [result.chunk.id for result in sparse],
        },
        weights,
        k,
    )
    results = [
        ScoredChunk(chunk=chunks[chunk_id], score=score, ranks={**ranks[chunk_id], "rrf": score})
        for chunk_id, score in fused
    ]
    tracing.record(output=tracing.chunk_summaries(results))
    return results


def section_key(chunk: Chunk) -> tuple[str, str, str | int] | None:
    """What the section cap counts by: the file and section, else the file and PDF page.

    `None` for a chunk with neither (e.g. every `fixed` Markdown chunk), which the cap
    leaves alone, so that it never turns into a limit per file.
    """
    if chunk.section:
        return (chunk.source, "section", chunk.section)
    if chunk.page is not None:
        return (chunk.source, "page", chunk.page)
    return None


def cap_per_section(chunks: Sequence[ScoredChunk], limit: int) -> list[ScoredChunk]:
    """Keep at most `limit` chunks per section, in order. `limit=0` keeps everything.

    The first chunk is always kept, so the retrieval confidence is unchanged.
    """
    if limit == 0:
        return list(chunks)
    counts: Counter[tuple[str, str, str | int]] = Counter()
    kept = []
    for result in chunks:
        key = section_key(result.chunk)
        if key is not None:
            if counts[key] >= limit:
                continue
            counts[key] += 1
        kept.append(result)
    return kept
