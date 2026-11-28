"""Data models shared by ingestion, retrieval and generation."""

from dataclasses import dataclass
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
    """A retrieved chunk. `ranks` maps each list name to the chunk's rank in it.

    Example: `{"dense": 3, "sparse": 1}`.
    """

    chunk: Chunk
    score: float
    ranks: dict[str, int]


@dataclass
class Answer:
    """The result of answering one question."""

    text: str
    citations: list[int]
    sources: list[ScoredChunk]
    confidence: float
    status: Literal["answered", "insufficient_context"]
    warnings: list[str]
