from rag.generate.prompt import SYSTEM_PROMPT, format_context
from rag.models import Chunk, ScoredChunk


def scored(
    text: str, source: str, section: str | None = None, page: int | None = None
) -> ScoredChunk:
    chunk = Chunk("id", text, source, section, page, 0, "headers", "hash")
    return ScoredChunk(chunk=chunk, score=0.1, ranks={})


def test_blocks_are_numbered_from_1_with_source_and_section_or_page() -> None:
    chunks = [
        scored("Set read_timeout.", "config.md", section="Configuration > Timeouts"),
        scored("From the manual.", "manual.pdf", page=3),
        scored("No header here.", "notes.md"),
    ]

    assert format_context(chunks) == (
        "[1] config.md — Configuration > Timeouts\nSet read_timeout.\n\n"
        "[2] manual.pdf — page 3\nFrom the manual.\n\n"
        "[3] notes.md\nNo header here."
    )


def test_chunk_text_is_left_raw() -> None:
    text = "```python\nif x:\n    raise Error('ERR-429')  # see [7]\n```"

    assert format_context([scored(text, "a.md")]) == f"[1] a.md\n{text}"


def test_no_chunks_give_an_empty_context() -> None:
    assert format_context([]) == ""


def test_system_prompt_asks_for_the_refusal_json() -> None:
    for key in ("found", "missing", "check_manually"):
        assert f'"{key}"' in SYSTEM_PROMPT
