import hashlib
from pathlib import Path

import pytest

from rag.config import ChunkingConfig
from rag.ingest.chunkers import chunk_document, content_hash, fixed_windows, split_sections
from rag.models import Chunk, Document

FIXTURE = (Path(__file__).parent / "fixtures" / "headers.md").read_text(encoding="utf-8")
SIZE, OVERLAP = 300, 50


def markdown_chunks(strategy: str, text: str = FIXTURE) -> list[Chunk]:
    config = ChunkingConfig(
        strategy=strategy,
        chunk_size=SIZE,
        chunk_overlap=OVERLAP,
        semantic_breakpoint_percentile=95,
        semantic_min_chars=200,
    )
    return chunk_document(Document(source="guide.md", text=text, pages=None), config)


@pytest.mark.parametrize(("size", "overlap"), [(10, 3), (10, 0), (7, 6), (100, 20)])
def test_fixed_windows_overlap_exactly(size: int, overlap: int) -> None:
    text = "".join(chr(0x100 + i) for i in range(257))

    windows = fixed_windows(text, size, overlap)

    assert all(len(window) == size for window in windows[:-1])
    assert overlap < len(windows[-1]) <= size
    for previous, current in zip(windows, windows[1:], strict=False):
        assert current[:overlap] == previous[len(previous) - overlap :]
    # Dropping each overlap rebuilds the text, so nothing is lost or repeated.
    assert windows[0] + "".join(window[overlap:] for window in windows[1:]) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        ("abc", ["abc"]),
        ("abcd", ["abcd"]),
        ("abcde", ["abcd", "cde"]),
        ("abcdef", ["abcd", "cdef"]),
    ],
)
def test_fixed_windows_edges(text: str, expected: list[str]) -> None:
    assert fixed_windows(text, 4, 2) == expected


@pytest.mark.parametrize("overlap", [-1, 4, 5])
def test_fixed_windows_rejects_bad_overlap(overlap: int) -> None:
    with pytest.raises(ValueError):
        fixed_windows("abc", 4, overlap)


def test_header_section_paths() -> None:
    sections = [chunk.section for chunk in markdown_chunks("headers")]

    assert list(dict.fromkeys(sections)) == [
        None,
        "Configuration",
        "Configuration > Timeouts > read_timeout",
        "Configuration > Timeouts > write_timeout",
        "Configuration > Logging",
        "Reference",
    ]


def test_indented_hash_lines_are_not_headers() -> None:
    markdown = (
        "# Top\n\nIntro.\n\n"
        "    # a shell comment in an indented code block\n    pip install x\n\n"
        "\t# indented with a tab\n\n"
        "   ## Three spaces is still a header\n\nbody\n"
    )

    sections = split_sections(markdown)

    assert [path for path, _ in sections] == ["Top", "Top > Three spaces is still a header"]
    assert "    # a shell comment in an indented code block" in sections[0][1]
    assert "\t# indented with a tab" in sections[0][1]


def test_header_chunks_respect_size_and_split_long_sections() -> None:
    chunks = markdown_chunks("headers")

    assert all(len(chunk.text) <= SIZE for chunk in chunks)
    long_section = [c for c in chunks if c.section == "Configuration > Timeouts > write_timeout"]
    assert len(long_section) > 1
    joined = "\n".join(chunk.text for chunk in long_section)
    assert all(f"Paragraph {n} " in joined for n in range(1, 13))


def test_section_body_is_copied_verbatim() -> None:
    bodies = dict(split_sections(FIXTURE))

    # Indentation, blank lines and a `#` comment inside a code block all survive.
    assert bodies["Configuration"] == (
        "How to configure the server.\n\n```yaml\n# not a header\nserver:\n"
        "  port: 8080\n\n  host: localhost\n```"
    )
    assert bodies["Configuration > Timeouts > read_timeout"] == (
        "read_timeout defaults to 30 seconds.\n\n#### Notes\n\nLevel four headers stay in the body."
    )


@pytest.mark.parametrize(
    ("header", "title"),
    [
        ("JSON Responses { #json-responses }", "JSON Responses"),
        ("JSON Responses {#json-responses}", "JSON Responses"),
        ("The `/items/{item_id}` path { #item-path }", "The `/items/{item_id}` path"),
        ("The path `/items/{item_id}`", "The path `/items/{item_id}`"),
        ("Using C# and {braces}", "Using C# and {braces}"),
    ],
)
def test_anchor_tags_are_removed_from_section_paths(header: str, title: str) -> None:
    markdown = f"# Top {{ #top }}\n\n## {header}\n\nBody"

    assert split_sections(markdown) == [(f"Top > {title}", "Body")]


def test_split_keeps_indentation_at_chunk_start() -> None:
    code = "\n".join(f"    value_{n:02d} = {n}" for n in range(40))

    chunks = markdown_chunks("headers", f"# Code\n\n```\n{code}\n```")

    assert len(chunks) > 1
    assert all(chunk.text.startswith("    value_") for chunk in chunks[1:])


def test_markdown_without_headers_has_no_section() -> None:
    [chunk] = markdown_chunks("headers", "Just a paragraph.")

    assert (chunk.text, chunk.section, chunk.page) == ("Just a paragraph.", None, None)


def test_fixed_strategy_ignores_headers() -> None:
    chunks = markdown_chunks("fixed")

    assert [chunk.text for chunk in chunks] == fixed_windows(FIXTURE, SIZE, OVERLAP)
    assert all(chunk.section is None and chunk.page is None for chunk in chunks)


@pytest.mark.parametrize("strategy", ["fixed", "headers"])
def test_pdf_is_chunked_page_by_page(strategy: str) -> None:
    pages = ["# not a header\n" + "alpha " * 100, "", "beta " * 10]
    document = Document(source="m.pdf", text="\n\n".join(pages), pages=pages)
    config = ChunkingConfig(
        strategy=strategy,
        chunk_size=SIZE,
        chunk_overlap=OVERLAP,
        semantic_breakpoint_percentile=95,
        semantic_min_chars=200,
    )

    chunks = chunk_document(document, config)

    assert [chunk.page for chunk in chunks] == [1] * (len(chunks) - 1) + [3]
    assert len(chunks) > 2
    assert all(chunk.section is None and len(chunk.text) <= SIZE for chunk in chunks)
    assert not any("alpha" in chunk.text and "beta" in chunk.text for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("strategy", ["fixed", "headers"])
def test_ids_are_deterministic(strategy: str) -> None:
    first, second = markdown_chunks(strategy), markdown_chunks(strategy)

    assert first == second
    assert [chunk.id for chunk in first] == [f"{strategy}:guide.md:{i}" for i in range(len(first))]
    assert all(chunk.strategy == strategy for chunk in first)
    assert all(chunk.content_hash == content_hash(chunk.text) for chunk in first)


def test_content_hash_ignores_case_and_whitespace() -> None:
    assert content_hash("  Hello\n\n  WORLD\t") == content_hash("hello world")
    assert content_hash("hello world") != content_hash("helloworld")
    assert content_hash("Hello  World") == hashlib.sha256(b"hello world").hexdigest()


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ("A > B", "guide.md | A > B\nBody"),
        (None, "guide.md\nBody"),
    ],
)
def test_indexed_text(section: str | None, expected: str) -> None:
    chunk = Chunk("id", "Body", "guide.md", section, None, 0, "headers", "hash")

    assert chunk.indexed_text == expected
    assert chunk.text == "Body"
