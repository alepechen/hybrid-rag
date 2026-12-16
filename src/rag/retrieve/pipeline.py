"""The retrieval pipeline: dense and/or sparse search, fusion, then reranking."""

from collections.abc import Sequence
from dataclasses import dataclass

from chromadb.api.models.Collection import Collection

from rag import tracing
from rag.config import MODES, STRATEGIES, Config
from rag.ingest.embed import Embedder
from rag.ingest.index import open_client, open_collection
from rag.models import ScoredChunk
from rag.retrieve.dense import dense_search
from rag.retrieve.fusion import weighted_rrf
from rag.retrieve.rerank import rerank as rerank_chunks
from rag.retrieve.sparse import SparseIndex


@dataclass
class RetrievalResult:
    """The top `final_k` chunks, best first, and a confidence from 0 to 1.

    Each chunk's `score` is the one that set the order: the reranker's if it ran,
    otherwise the RRF score (hybrid) or the dense or sparse score.
    """

    chunks: list[ScoredChunk]
    confidence: float


class Retriever:
    """Retrieves chunks for questions, reusing what is costly to set up.

    Each collection is opened, and its BM25 index built, the first time it is needed and
    then kept. Create a new `Retriever` after re-ingesting. Use as a context manager, or
    call `close()`.
    """

    def __init__(self, config: Config, embedder: Embedder | None = None) -> None:
        self.config = config
        self._embedder = embedder or Embedder.from_config(config)
        self._client = open_client(config.paths.chroma_dir)
        self._collections: dict[str, Collection] = {}
        self._sparse: dict[str, SparseIndex] = {}

    def __enter__(self) -> "Retriever":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._embedder.close()

    @tracing.observe("retrieve")
    def retrieve(
        self, question: str, mode: str, strategy: str, rerank: bool | None = None
    ) -> RetrievalResult:
        """Return the best chunks for `question`. `rerank=None` follows the config.

        `dense` and `sparse` use that one list as it is; `hybrid` fuses both. Sparse mode
        embeds nothing, so it makes no API calls.

        The confidence is always on the reranker's scale, so one threshold works for every
        setting. With reranking off, the model still scores the returned chunks and the
        best score is the confidence. It does not change which chunks come back or their
        order.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, not {strategy!r}")
        settings = self.config.retrieval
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
            candidates = self._candidates(question, mode, strategy)
            if rerank:
                result = rerank_chunks(
                    question,
                    candidates,
                    self.config.reranker.model,
                    max_candidates=settings.rerank_candidates,
                    final_k=settings.final_k,
                )
                final = RetrievalResult(result.chunks, result.confidence)
            else:
                top = candidates[: settings.final_k]
                scored = rerank_chunks(
                    question,
                    top,
                    self.config.reranker.model,
                    max_candidates=len(top),
                    final_k=len(top),
                )
                final = RetrievalResult(top, scored.confidence)
            tracing.record(
                output={
                    "chunks": tracing.chunk_summaries(final.chunks),
                    "confidence": final.confidence,
                }
            )
            return final

    def _candidates(self, question: str, mode: str, strategy: str) -> list[ScoredChunk]:
        """The ordered list that goes to the reranker."""
        settings = self.config.retrieval
        collection = self._collection(strategy)
        dense: list[ScoredChunk] = []
        sparse: list[ScoredChunk] = []
        if mode != "sparse":
            dense = dense_search(question, collection, self._embedder, settings.k_dense)
        if mode != "dense":
            sparse = self._sparse_index(strategy).search(question, settings.k_sparse)
        if mode == "dense":
            return dense
        if mode == "sparse":
            return sparse
        return _fuse(
            dense,
            sparse,
            weights={"dense": settings.weight_dense, "sparse": settings.weight_sparse},
            k=settings.rrf_k,
        )

    def _collection(self, strategy: str) -> Collection:
        if strategy not in self._collections:
            self._collections[strategy] = open_collection(self._client, strategy)
        return self._collections[strategy]

    def _sparse_index(self, strategy: str) -> SparseIndex:
        if strategy not in self._sparse:
            self._sparse[strategy] = SparseIndex.from_collection(self._collection(strategy))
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
        chunks[result.chunk.id] = result.chunk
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
