"""Fixed-size (plain sliding window), header-based (recursive splitting inside header
sections) and semantic chunkers."""

import hashlib
import logging
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING

from langchain_text_splitters import (
    CharacterTextSplitter,
    ExperimentalMarkdownSyntaxTextSplitter,
    RecursiveCharacterTextSplitter,
)

from rag.config import ChunkingConfig
from rag.models import Chunk, Document

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

# These define the header strategy rather than tune it, so they are not in config.yaml.
HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]

# An explicit heading ID such as `{ #json-responses }`. It is link markup, not part of the title.
_HEADER_ANCHOR = re.compile(r"\s*\{\s*#[^{}\s]+\s*\}$")


def content_hash(text: str) -> str:
    """SHA-256 of the text, ignoring differences in case and whitespace."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def fixed_windows(text: str, size: int, overlap: int) -> list[str]:
    """Slide a window of `size` characters, sharing `overlap` characters with the previous one.

    The baseline: it cuts through words, sentences and code blocks on purpose. The last
    window may be shorter. `separator=""` makes the splitter a plain window, and
    `strip_whitespace=False` keeps sizes and overlap exact.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    splitter = CharacterTextSplitter(
        separator="", chunk_size=size, chunk_overlap=overlap, strip_whitespace=False
    )
    return splitter.split_text(text)


_RULE = re.compile(r"^ {0,3}([-*_])( *\1){2,} *$", re.MULTILINE)


def _letters(text: str) -> str:
    """The text without blank space and horizontal rules, which the splitter may drop."""
    return "".join(_RULE.sub("", text).split())


def split_sections(markdown: str) -> list[tuple[str | None, str]]:
    """Split Markdown on `#`, `##` and `###` into `(header path, text)` pairs, in order.

    The path looks like `Configuration > Timeouts > read_timeout`, and is `None` for text
    before the first header. Anchor tags are left out of the path. The header line stays in
    the text. Indentation and blank lines are kept, so code and YAML examples survive.

    The splitter puts every code block in a piece of its own, so neighbouring pieces with
    the same headings are joined again. It silently drops everything after a code fence
    that is never closed; if the pieces do not add up to the input, this returns the whole
    document as one section without a path, and logs a warning.
    """
    splitter = ExperimentalMarkdownSyntaxTextSplitter(HEADERS, strip_headers=False)
    parts = splitter.split_text(markdown)
    if _letters("".join(part.page_content for part in parts)) != _letters(markdown):
        logger.warning("Markdown splitter lost text (an unclosed code fence?); not splitting it")
        return [(None, markdown)] if markdown.strip() else []

    sections: list[tuple[str | None, str]] = []
    previous: tuple[str, ...] | None = None
    for part in parts:
        titles = tuple(_HEADER_ANCHOR.sub("", part.metadata.get(key, "")) for _, key in HEADERS)
        if titles == previous:
            path, text = sections[-1]
            sections[-1] = (path, text + part.page_content)
        else:
            path = " > ".join(title for title in titles if title)
            sections.append((path or None, part.page_content))
        previous = titles
    # A heading with nothing under it (`## Timeouts` straight before `### read_timeout`) would
    # be a chunk of its own, so it goes in front of the next section's text.
    merged: list[tuple[str | None, str]] = []
    pending = ""
    for path, text in sections:
        text = pending + text
        pending = ""
        if all(line.startswith("#") for line in text.split("\n") if line.strip()):
            pending = text.rstrip("\n") + "\n\n"
        elif text.strip():
            merged.append((path, text.strip("\n")))
    if pending.strip():
        merged.append((sections[-1][0], pending.strip("\n")))
    return merged


def split_recursive(text: str, size: int, overlap: int) -> list[str]:
    """Return `text` whole if it fits, else split it at the most natural boundaries."""
    if len(text) <= size:
        return [text]
    # The splitter's own whitespace stripping would remove the first line's indentation.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, strip_whitespace=False
    )
    return [piece.strip("\n").rstrip() for piece in splitter.split_text(text)]


def _pieces(
    document: Document, config: ChunkingConfig, embeddings: "Embeddings | None"
) -> Iterator[tuple[str, str | None, int | None]]:
    """Yield `(text, section, page)` for every piece of a document, in reading order."""
    size, overlap = config.chunk_size, config.chunk_overlap
    if config.strategy == "semantic":
        if embeddings is None:
            raise ValueError("the semantic strategy needs an embeddings object")
        from rag.ingest.semantic import split_semantic  # slow to import, and rarely used

        if document.pages is not None:
            for page, page_text in enumerate(document.pages, start=1):
                for text, _ in split_semantic(page_text, config, embeddings, sections=False):
                    yield text, None, page
        else:
            for text, section in split_semantic(document.text, config, embeddings, sections=True):
                yield text, section, None
        return
    if config.strategy == "fixed":
        split = fixed_windows
    elif config.strategy == "headers":
        split = split_recursive
    else:
        raise ValueError(f"unknown chunking strategy: {config.strategy}")

    if document.pages is not None:
        # PDFs have no reliable headers. Splitting page by page keeps the page number.
        for page, page_text in enumerate(document.pages, start=1):
            for text in split(page_text, size, overlap):
                yield text, None, page
    elif config.strategy == "headers":
        for section, body in split_sections(document.text):
            for text in split(body, size, overlap):
                yield text, section, None
    else:
        for text in split(document.text, size, overlap):
            yield text, None, None


def chunk_document(
    document: Document, config: ChunkingConfig, embeddings: "Embeddings | None" = None
) -> list[Chunk]:
    """Chunk one document with the configured strategy.

    `embeddings` is only used by the `semantic` strategy, which needs it.

    Chunk IDs depend only on the strategy, source and position, so re-ingesting an
    unchanged document gives the same IDs. Blank pieces are dropped.
    """
    pieces = (piece for piece in _pieces(document, config, embeddings) if piece[0].strip())
    return [
        Chunk(
            id=f"{config.strategy}:{document.source}:{index}",
            text=text,
            source=document.source,
            section=section,
            page=page,
            chunk_index=index,
            strategy=config.strategy,
            content_hash=content_hash(text),
        )
        for index, (text, section, page) in enumerate(pieces)
    ]
