"""Duplicate removal: exact (by content hash) and near (by embedding similarity)."""

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from rag.models import Chunk

logger = logging.getLogger(__name__)

MAX_LOGGED_EXAMPLES = 5
PREVIEW_CHARS = 60


@dataclass
class DedupResult:
    """The chunks to keep, in their original order, and the ones that were dropped."""

    kept: list[Chunk]
    dropped: list[Chunk]


def deduplicate(chunks: Iterable[Chunk]) -> DedupResult:
    """Drop every chunk whose `content_hash` appeared earlier, keeping the first one.

    Pass all of a run's chunks in one call, so duplicates across documents are caught.
    Kept chunks are not renumbered, so their IDs can have gaps in `chunk_index`.
    """
    first_by_hash: dict[str, Chunk] = {}
    result = DedupResult(kept=[], dropped=[])
    examples: list[tuple[Chunk, Chunk]] = []
    for chunk in chunks:
        if chunk.content_hash not in first_by_hash:
            first_by_hash[chunk.content_hash] = chunk
            result.kept.append(chunk)
        else:
            result.dropped.append(chunk)
            if len(examples) < MAX_LOGGED_EXAMPLES:
                examples.append((chunk, first_by_hash[chunk.content_hash]))

    logger.info("Dropped %d duplicate chunk(s)", len(result.dropped))
    for duplicate, first in examples:
        preview = " ".join(duplicate.text.split())[:PREVIEW_CHARS]
        logger.info("  %s duplicates %s: %r", duplicate.id, first.id, preview)
    return result


@dataclass
class NearDedupResult:
    """The chunks to keep with their vectors, and the ones that were dropped."""

    kept: list[Chunk]
    vectors: list[list[float]]
    dropped: list[Chunk]


def _unit_vectors(vectors: list[list[float]]) -> np.ndarray:
    """Each vector scaled to length 1, so a dot product is the cosine similarity.

    An all-zero vector stays zero, so its similarity to everything is 0 and it is never
    dropped as a duplicate.
    """
    matrix = np.asarray(vectors, dtype=np.float64)
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(lengths == 0, 1.0, lengths)


def _most_similar(unit: np.ndarray, kept_rows: list[int], row: int) -> tuple[int | None, float]:
    """The kept row closest to `row`, and the similarity. `(None, 0.0)` if nothing is kept yet."""
    if not kept_rows:
        return None, 0.0
    similarities = unit[kept_rows] @ unit[row]
    best = int(np.argmax(similarities))
    return kept_rows[best], float(similarities[best])


def near_deduplicate(
    chunks: list[Chunk], vectors: list[list[float]], threshold: float
) -> NearDedupResult:
    """Drop every chunk whose cosine similarity to an already kept chunk is above `threshold`.

    Chunks are checked in order, so the first of a group of near-duplicates is the one
    kept. A dropped chunk is not compared with later ones. Each drop logs both chunk IDs
    and the similarity. At this corpus size, comparing against every kept chunk is fast
    enough.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")
    result = NearDedupResult(kept=[], vectors=[], dropped=[])
    if not chunks:
        return result

    unit = _unit_vectors(vectors)
    kept_rows: list[int] = []
    for row, chunk in enumerate(chunks):
        twin, similarity = _most_similar(unit, kept_rows, row)
        if twin is not None and similarity > threshold:
            result.dropped.append(chunk)
            logger.info(
                "Near-duplicate: dropped %s, similar to %s (%.3f)",
                chunk.id,
                chunks[twin].id,
                similarity,
            )
        else:
            kept_rows.append(row)
            result.kept.append(chunk)
            result.vectors.append(vectors[row])
    logger.info("Dropped %d near-duplicate chunk(s)", len(result.dropped))
    return result
