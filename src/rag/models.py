"""Data models shared by ingestion, retrieval and generation."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Document:
    """A loaded source file. `pages` is set for PDFs only."""

    source: str
    text: str
    pages: list[str] | None


@dataclass
class Chunk:
    """A piece of a document, as stored in the index."""

    id: str
    text: str
    source: str
    section: str | None
    page: int | None
    chunk_index: int
    strategy: str
    content_hash: str

    @property
    def indexed_text(self) -> str:
        """The text to embed and BM25-index. `text` itself stays raw.

        The source and header path add keywords and meaning to both searches. The
        ` | section` part is left out when there is no section.
        """
        header = f"{self.source} | {self.section}" if self.section else self.source
        return f"{header}\n{self.text}"


@dataclass
class ScoredChunk:
    """A retrieved chunk, with a record of how each retrieval step placed it.

    `ranks` holds the 1-based rank under "dense" and "sparse", and the score under "rrf"
    and "rerank". A key is missing if that step didn't run or didn't return the chunk.
    Example: `{"dense": 3, "sparse": 1, "rrf": 0.0160, "rerank": 0.98}`.
    """

    chunk: Chunk
    score: float
    ranks: dict[str, float]


@dataclass
class Answer:
    """The result of answering one question."""

    text: str
    citations: list[int]
    sources: list[ScoredChunk]
    confidence: float
    status: Literal["answered", "insufficient_context"]
    warnings: list[str]
    # `retrieval`, `citation_coverage`, `completeness` and `composite`. `confidence` is the
    # composite. A refusal has only `retrieval`, which is also its `confidence`.
    confidence_breakdown: dict[str, float] = field(default_factory=dict)
    # `found`, `missing` and `check_manually` (source file names). Set on a refusal that has
    # this structure: every gate refusal, and an LLM refusal that returned valid JSON.
    refusal: dict[str, list[str]] | None = None
