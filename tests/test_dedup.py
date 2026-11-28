import logging

import pytest

from rag.config import ChunkingConfig
from rag.ingest.chunkers import chunk_document, content_hash
from rag.ingest.dedup import deduplicate
from rag.models import Chunk, Document


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(chunk_id, text, "a.md", None, None, 0, "headers", content_hash(text))


def test_duplicated_paragraph_is_dropped_exactly_once() -> None:
    repeated = "Restart the server after changing any timeout."
    markdown = f"# A\n\n{repeated}\n\n# B\n\nSomething else.\n\n# C\n\n{repeated}"
    config = ChunkingConfig(strategy="headers", chunk_size=800, chunk_overlap=120)
    chunks = chunk_document(Document("a.md", markdown, None), config)

    result = deduplicate(chunks)

    assert [chunk.section for chunk in result.kept] == ["A", "B"]
    assert [chunk.section for chunk in result.dropped] == ["C"]
    assert [chunk.id for chunk in result.kept] == ["headers:a.md:0", "headers:a.md:1"]


def test_duplicates_across_documents_keep_the_first() -> None:
    config = ChunkingConfig(strategy="headers", chunk_size=800, chunk_overlap=120)
    chunks = [
        chunk
        for source, text in [("a.md", "Shared   Footer"), ("b.md", "shared footer")]
        for chunk in chunk_document(Document(source, text, None), config)
    ]

    result = deduplicate(chunks)

    assert [chunk.source for chunk in result.kept] == ["a.md"]
    assert [chunk.source for chunk in result.dropped] == ["b.md"]


def test_identical_chunk_objects_keep_one() -> None:
    chunk = make_chunk("1", "same")

    result = deduplicate([chunk, make_chunk("1", "same")])

    assert len(result.kept) == 1
    assert len(result.dropped) == 1


def test_no_duplicates_and_empty_input() -> None:
    chunks = [make_chunk("1", "one"), make_chunk("2", "two")]

    assert deduplicate(chunks).kept == chunks
    assert deduplicate(chunks).dropped == []
    assert deduplicate([]).kept == []


def test_log_has_count_and_at_most_five_examples(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)

    deduplicate(make_chunk(str(i), "same text") for i in range(9))

    messages = [record.getMessage() for record in caplog.records]
    assert messages[0] == "Dropped 8 duplicate chunk(s)"
    assert messages[1:] == [f"  {i} duplicates 0: 'same text'" for i in range(1, 6)]
