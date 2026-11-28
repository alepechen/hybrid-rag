"""Exact-duplicate removal by content hash."""

import logging
from collections.abc import Iterable
from dataclasses import dataclass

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
        first = first_by_hash.setdefault(chunk.content_hash, chunk)
        if first is chunk:
            result.kept.append(chunk)
            continue
        result.dropped.append(chunk)
        if len(examples) < MAX_LOGGED_EXAMPLES:
            examples.append((chunk, first))

    logger.info("Dropped %d duplicate chunk(s)", len(result.dropped))
    for duplicate, first in examples:
        preview = " ".join(duplicate.text.split())[:PREVIEW_CHARS]
        logger.info("  %s duplicates %s: %r", duplicate.id, first.id, preview)
    return result
