"""Semantic chunker: splits where the topic changes, using LangChain's `SemanticChunker`."""

import re
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker

from rag.config import ChunkingConfig
from rag.ingest.chunkers import _HEADER_ANCHOR, HEADERS, split_recursive
from rag.ingest.embed import Embedder

# A fenced block runs from its opening fence line to a closing fence of the same kind, or
# to the end of the text if it is never closed.
_FENCED_BLOCK = re.compile(
    r"^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]*\1[ \t]*$|\Z)", re.MULTILINE | re.DOTALL
)
_HEADER_LINE = re.compile(rf"^(#{{1,{len(HEADERS)}}})[ \t]+(.+?)[ \t]*$", re.MULTILINE)


class CachedEmbeddings(Embeddings):
    """LangChain's `Embeddings` interface on top of the SQLite-cached `Embedder`.

    The chunker re-embeds the same sentences on every run, so this serves them from the
    cache. `hits` and `misses` add up the counts of every call, for the ingest summary.
    """

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self.hits = 0
        self.misses = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        result = self._embedder.embed(texts)
        self.hits += result.hits
        self.misses += result.misses
        return result.vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@dataclass
class ProtectedText:
    """Text whose fenced code blocks are swapped for punctuation-free placeholder tokens."""

    text: str
    blocks: list[str]
    prefix: str

    def restore(self, text: str) -> str:
        """Put the code blocks back in place of their placeholders."""

        def block(match: re.Match[str]) -> str:
            index = int(match.group(1))
            return self.blocks[index] if index < len(self.blocks) else match.group(0)

        return re.sub(rf"{self.prefix}(\d+)", block, text)


def protect_code_blocks(text: str) -> ProtectedText:
    """Replace each fenced code block with a token like `CODEBLOCK7`.

    The chunker splits sentences at `.`, `?` and `!`, which would cut code apart. The
    token has no punctuation, so a block can only end up whole inside one chunk.
    """
    prefix = "CODEBLOCK"
    while prefix in text:  # never confuse a token with text that is already there
        prefix += "X"
    blocks: list[str] = []

    def replace(match: re.Match[str]) -> str:
        blocks.append(match.group(0))
        return f"{prefix}{len(blocks) - 1}"

    return ProtectedText(_FENCED_BLOCK.sub(replace, text), blocks, prefix)


def _headers(text: str) -> list[tuple[int, int, str]]:
    """`(offset, level, title)` of every `#`, `##` and `###` header line in `text`."""
    return [
        (match.start(), len(match.group(1)), _HEADER_ANCHOR.sub("", match.group(2)))
        for match in _HEADER_LINE.finditer(text)
    ]


def _section_at(headers: list[tuple[int, int, str]], position: int) -> str | None:
    """The header path (`A > B > C`) in force at `position`, or `None` before any header."""
    titles: dict[int, str] = {}
    for offset, level, title in headers:
        if offset > position:
            break
        titles = {lvl: t for lvl, t in titles.items() if lvl < level}
        titles[level] = title
    return " > ".join(titles[level] for level in sorted(titles)) or None


def _content_start(text: str, start: int, end: int) -> int:
    """Where the first line that isn't blank or a header begins, within `text[start:end]`.

    A chunk can begin with its own header line. Its section should be the header's path
    rather than the previous one, so the position is taken after the header lines.
    """
    offset = start
    for line in text[start:end].splitlines(keepends=True):
        if line.strip() and not _HEADER_LINE.match(line):
            return offset
        offset += len(line)
    return start


def _locate(text: str, piece: str, start: int) -> tuple[int, int]:
    """Find `piece` in `text` at or after `start`, ignoring differences in whitespace.

    The chunker joins sentences with single spaces. Matching on words lets us cut the
    original text, with its newlines and indentation, instead.
    """
    pattern = r"\s+".join(map(re.escape, piece.split()))
    match = re.compile(pattern).search(text, start)
    if match is None:
        raise RuntimeError(f"semantic chunker returned text not found in the document: {piece!r}")
    return match.start(), match.end()


Span = tuple[int, int]  # start and end offsets in the protected text


def _chunk_spans(
    protected: ProtectedText, config: ChunkingConfig, embeddings: Embeddings
) -> list[Span]:
    """Run LangChain's chunker and find each piece's place in the protected text."""
    chunker = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=config.semantic_breakpoint_percentile,
        min_chunk_size=config.semantic_min_chars,
    )
    spans: list[Span] = []
    position = 0
    for piece in chunker.split_text(protected.text):
        if not piece.strip():
            continue
        start, end = _locate(protected.text, piece, position)
        spans.append((start, end))
        position = end
    return spans


def _join_short_spans(protected: ProtectedText, spans: list[Span], min_chars: int) -> list[Span]:
    """Join each span shorter than `min_chars` to the one after it; the last, to the one before.

    The chunker's own minimum can leave a short last chunk, and it counts a code block as
    one short token. So lengths here are measured with the code blocks put back.
    """

    def is_short(span: Span) -> bool:
        return len(protected.restore(protected.text[span[0] : span[1]])) < min_chars

    merged: list[Span] = []
    for span in spans:
        if merged and is_short(merged[-1]):
            span = (merged.pop()[0], span[1])
        merged.append(span)
    if len(merged) > 1 and is_short(merged[-1]):
        _, tail_end = merged.pop()
        merged[-1] = (merged[-1][0], tail_end)
    return merged


def split_semantic(
    text: str, config: ChunkingConfig, embeddings: Embeddings, sections: bool
) -> list[tuple[str, str | None]]:
    """Split `text` at topic changes. Returns `(chunk text, section)` pairs in reading order.

    A chunk's section is the header path in force where it starts. It is `None` unless
    `sections` is set, which is for Markdown only. Chunks shorter than `semantic_min_chars`
    are joined to a neighbour, and chunks longer than `chunk_size` are split again.
    """
    if not text.strip():
        return []
    protected = protect_code_blocks(text)
    spans = _chunk_spans(protected, config, embeddings)
    spans = _join_short_spans(protected, spans, config.semantic_min_chars)

    headers = _headers(protected.text) if sections else []
    result = []
    for start, end in spans:
        section = _section_at(headers, _content_start(protected.text, start, end))
        chunk = protected.restore(protected.text[start:end])
        for piece in split_recursive(chunk, config.chunk_size, config.chunk_overlap):
            result.append((piece, section))
    return result
