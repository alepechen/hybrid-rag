"""In-memory BM25 retrieval.

The index is rebuilt from Chroma and never saved. Chroma is the only stored index, so
dense and sparse search can't drift apart.
"""

import logging
import re
import time
from collections.abc import Sequence

from chromadb.api.models.Collection import Collection
from rank_bm25 import BM25Okapi

from rag import tracing
from rag.ingest.index import to_chunk
from rag.models import Chunk, ScoredChunk

logger = logging.getLogger(__name__)

# Letters, digits and `_`, optionally joined by single dots or hyphens. This keeps
# identifiers such as `max_retries`, `server.port` and `ERR-429` whole. No stemming.
_TOKEN = re.compile(r"[a-z0-9_]+(?:[.\-][a-z0-9_]+)*")


def tokenize(text: str) -> list[str]:
    """Split text into lowercase BM25 tokens. Used for both chunks and questions."""
    return _TOKEN.findall(text.lower())


class SparseIndex:
    """A BM25 index over each chunk's indexed text, the same text that gets embedded."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        # A fixed order makes ties come out the same way however the chunks arrived.
        self._chunks = sorted(chunks, key=lambda chunk: (chunk.source, chunk.chunk_index))
        corpus = [tokenize(chunk.indexed_text) for chunk in self._chunks]
        self._token_sets = [set(tokens) for tokens in corpus]
        # BM25Okapi divides by the number of documents, so it can't take an empty corpus.
        self._bm25 = BM25Okapi(corpus) if corpus else None

    @classmethod
    def from_collection(cls, collection: Collection) -> "SparseIndex":
        """Build the index from every record in a Chroma collection."""
        start = time.perf_counter()
        records = collection.get(include=["documents", "metadatas"])
        index = cls(
            [
                to_chunk(chunk_id, document, metadata)
                for chunk_id, document, metadata in zip(
                    records["ids"], records["documents"], records["metadatas"], strict=True
                )
            ]
        )
        logger.info(
            "Built BM25 index over %d documents in %.2f s", len(index), time.perf_counter() - start
        )
        return index

    def __len__(self) -> int:
        return len(self._chunks)

    @tracing.observe("sparse")
    def search(self, question: str, k: int) -> list[ScoredChunk]:
        """Return up to `k` chunks that share a token with the question, best first.

        Chunks with no token in common are left out, so they can't earn a rank in fusion.
        The list may therefore be shorter than `k`, or empty. Scores are raw BM25 values:
        they have no fixed range and are not comparable with dense scores.
        """
        if k < 1:
            raise ValueError("k must be at least 1")  # a negative k would drop matches instead
        tracing.record(input={"question": question, "k": k})
        query = tokenize(question)
        if self._bm25 is None or not query:
            tracing.record(output=[])
            return []
        scores = self._bm25.get_scores(query)
        # Match on shared tokens, not `score > 0`: in a small corpus a real match can score 0.
        words = set(query)
        matches = [i for i, tokens in enumerate(self._token_sets) if not words.isdisjoint(tokens)]
        matches.sort(key=lambda i: scores[i], reverse=True)  # stable, so ties keep their order
        results = [
            ScoredChunk(chunk=self._chunks[i], score=float(scores[i]), ranks={"sparse": rank})
            for rank, i in enumerate(matches[:k], start=1)
        ]
        tracing.record(output=tracing.chunk_summaries(results))
        return results
