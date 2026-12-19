"""Dense retrieval from Chroma."""

import time

from chromadb.api.models.Collection import Collection

from rag import tracing
from rag.ingest.embed import Embedder
from rag.ingest.index import to_chunk
from rag.models import ScoredChunk


@tracing.observe("dense")
def dense_search(
    question: str,
    collection: Collection,
    embedder: Embedder,
    k: int,
    cache_question: bool = True,
    timings: dict[str, float] | None = None,
) -> list[ScoredChunk]:
    """Return the `k` chunks closest to the question, best first.

    The score is the cosine similarity, `1 - cosine_distance`, so the collection must use
    cosine distance. It ranges from -1 to 1 and is not a confidence value. The question
    must be embedded with the same model as the collection, so pass the config's embedder.
    `cache_question=False` keeps the question out of the on-disk embedding cache.
    If `timings` is given, the seconds spent embedding the question and querying Chroma
    are stored in it as `embed` and `dense`.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    tracing.record(input={"question": question, "k": k})
    start = time.perf_counter()
    [vector] = embedder.embed([question], cache=cache_question).vectors
    embedded = time.perf_counter()
    result = collection.query(
        query_embeddings=[vector],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    if timings is not None:
        timings["embed"] = embedded - start
        timings["dense"] = time.perf_counter() - embedded
    # Chroma returns one list per query, and we sent one query.
    records = zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
        strict=True,
    )
    results = [
        ScoredChunk(
            chunk=to_chunk(chunk_id, document, metadata),
            score=1.0 - distance,
            ranks={"dense": rank},
        )
        for rank, (chunk_id, document, metadata, distance) in enumerate(records, start=1)
    ]
    tracing.record(output=tracing.chunk_summaries(results))
    return results
