"""System prompt and context blocks (Task 3)."""

from collections.abc import Sequence

from rag.models import Chunk, ScoredChunk

SYSTEM_PROMPT = """\
You answer questions using ONLY the numbered context blocks below.
Rules:
- End every sentence that states a fact with citations like [1] or [2][4].
- Copy config keys, function names and error codes exactly as written.
- Do not use outside knowledge.
- If the context does not contain the answer, reply with only this JSON and nothing else:
  {"found": ["what the context does say about the question"],
   "missing": ["what the question asks that the context lacks"],
   "check_manually": ["file names, as written in the block headers, worth reading"]}
  Use an empty list where nothing applies.
- At most 6 sentences."""


def format_context(chunks: Sequence[ScoredChunk]) -> str:
    """Number the chunks from 1, in the order given, as blocks for the LLM to cite.

    Block `[n]` is `chunks[n - 1]`. Its text is left raw, so that config keys and error
    codes can be copied exactly. Blocks are separated by a blank line.
    """
    return "\n\n".join(
        f"{_header(number, result.chunk)}\n{result.chunk.text}"
        for number, result in enumerate(chunks, start=1)
    )


def build_user_message(question: str, chunks: Sequence[ScoredChunk]) -> str:
    """The context blocks, then the question."""
    return f"{format_context(chunks)}\n\nQuestion: {question}"


def _header(number: int, chunk: Chunk) -> str:
    """`[n] source — section`, or `— page N` for a chunk with a page instead.

    A chunk can have neither: fixed-size chunks of Markdown have no section, nor does
    text before a file's first header. Its header is just `[n] source`.
    """
    location = chunk.section or (f"page {chunk.page}" if chunk.page is not None else None)
    label = f"[{number}] {chunk.source}"
    return f"{label} — {location}" if location else label
