"""Fixed-size, header-based and semantic chunkers."""

import hashlib
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from rag.config import ChunkingConfig
from rag.models import Chunk, Document

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings

# These define the header strategy rather than tune it, so they are not in config.yaml.
HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]

_LINE_TAG = re.compile(r"\s*@@(\d+)@@\s*$")
# An explicit heading ID such as `{ #json-responses }`. It is link markup, not part of the title.
_HEADER_ANCHOR = re.compile(r"\s*\{\s*#[^{}\s]+\s*\}$")


def content_hash(text: str) -> str:
    """SHA-256 of the text, ignoring differences in case and whitespace."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def fixed_windows(text: str, size: int, overlap: int) -> list[str]:
    """Slide a window of `size` characters, sharing `overlap` characters with the previous one.

    The last window may be shorter. It always adds some text not in the window before it.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    windows = []
    start = 0
    while start < len(text):
        windows.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return windows


def _header_title(tagged_title: str) -> str:
    """Remove the line tag and any trailing anchor from a header's text."""
    return _HEADER_ANCHOR.sub("", _LINE_TAG.sub("", tagged_title))


def _tag_line(number: int, line: str) -> str:
    """One line as `split_sections` passes it to the header splitter: stripped and numbered.

    The splitter strips indentation itself, so it would read `    # comment` in an indented
    code block as a header. Markdown never treats a line indented by 4 or more columns as
    a header, so such a line gets a `\\` before its `#`.
    """
    stripped = line.strip()
    if not stripped:
        return ""
    expanded = line.expandtabs(4)
    if stripped.startswith("#") and len(expanded) - len(expanded.lstrip()) >= 4:
        stripped = "\\" + stripped
    return f"{stripped} @@{number}@@"


def split_sections(markdown: str) -> list[tuple[str | None, str]]:
    """Split Markdown on `#`, `##` and `###` into `(header path, body)` pairs.

    The path looks like `Configuration > Timeouts > read_timeout`, and is `None` for text
    before the first header. Anchor tags are left out of the path. Header lines are not
    part of the body.

    `MarkdownHeaderTextSplitter` strips indentation and blank lines, which would break
    code and YAML examples. So it only decides where the sections are: each line is tagged
    with its line number, and the body is then copied from the original text.
    """
    lines = markdown.split("\n")
    tagged = "\n".join(_tag_line(number, line) for number, line in enumerate(lines))

    sections = []
    for part in MarkdownHeaderTextSplitter(HEADERS).split_text(tagged):
        numbers = [
            int(match.group(1))
            for tagged_line in part.page_content.split("\n")
            if (match := _LINE_TAG.search(tagged_line))
        ]
        if not numbers:
            continue
        titles = [_header_title(part.metadata.get(key, "")) for _, key in HEADERS]
        path = " > ".join(title for title in titles if title)
        body = "\n".join(lines[numbers[0] : numbers[-1] + 1])
        sections.append((path or None, body))
    return sections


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
