import logging

import pytest

from rag.config import ChunkingConfig
from rag.ingest.chunkers import chunk_document, content_hash
from rag.ingest.dedup import deduplicate, near_deduplicate
from rag.models import Chunk, Document


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(chunk_id, text, "a.md", None, None, 0, "headers", content_hash(text))


def test_duplicated_paragraph_is_dropped_exactly_once() -> None:
    repeated = "Restart the server after changing any timeout."
    # The heading is part of a chunk's text, so the same heading is what makes a repeat exact.
    markdown = f"# A\n\n{repeated}\n\n# B\n\nSomething else.\n\n# A\n\n{repeated}"
    config = ChunkingConfig(
        strategy="headers",
        chunk_size=800,
        chunk_overlap=120,
        semantic_breakpoint_percentile=95,
        semantic_min_chars=200,
    )
    chunks = chunk_document(Document("a.md", markdown, None), config)

    result = deduplicate(chunks)

    assert [chunk.section for chunk in result.kept] == ["A", "B"]
    assert [chunk.section for chunk in result.dropped] == ["A"]
    assert [chunk.id for chunk in result.kept] == ["headers:a.md:0", "headers:a.md:1"]


def test_duplicates_across_documents_keep_the_first() -> None:
    config = ChunkingConfig(
        strategy="headers",
        chunk_size=800,
        chunk_overlap=120,
        semantic_breakpoint_percentile=95,
        semantic_min_chars=200,
    )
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


def vector_with_similarity(similarity: float) -> list[float]:
    """A unit vector whose cosine similarity to `[1, 0]` is `similarity`."""
    return [similarity, (1 - similarity**2) ** 0.5]


def test_reworded_paragraph_at_097_is_dropped_and_at_090_is_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    chunks = [make_chunk("a", "original"), make_chunk("b", "reworded"), make_chunk("c", "other")]
    vectors = [[1.0, 0.0], vector_with_similarity(0.97), vector_with_similarity(0.90)]

    result = near_deduplicate(chunks, vectors, 0.95)

    assert [chunk.id for chunk in result.kept] == ["a", "c"]
    assert [chunk.id for chunk in result.dropped] == ["b"]
    assert result.vectors == [vectors[0], vectors[2]]
    assert "Near-duplicate: dropped b, similar to a (0.970)" in caplog.text


def test_near_duplicates_are_compared_with_kept_chunks_only() -> None:
    # b is 0.96 from a, so it is dropped. c is 0.96 from b but only 0.85 from a, so it stays.
    chunks = [make_chunk(name, name) for name in "abc"]
    vectors = [[1.0, 0.0], vector_with_similarity(0.96), vector_with_similarity(0.85)]

    result = near_deduplicate(chunks, vectors, 0.95)

    assert [chunk.id for chunk in result.kept] == ["a", "c"]


def test_near_dedup_ignores_vector_length_and_handles_zero_vectors() -> None:
    chunks = [make_chunk(name, name) for name in "abc"]

    result = near_deduplicate(chunks, [[1.0, 0.0], [5.0, 0.0], [0.0, 0.0]], 0.95)

    assert [chunk.id for chunk in result.kept] == ["a", "c"]


def test_near_dedup_checks_lengths_and_accepts_empty_input() -> None:
    with pytest.raises(ValueError, match="1 chunks but 0 vectors"):
        near_deduplicate([make_chunk("a", "x")], [], 0.95)
    assert near_deduplicate([], [], 0.95).kept == []
