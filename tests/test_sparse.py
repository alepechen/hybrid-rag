import logging
from pathlib import Path

import pytest

from rag.ingest.chunkers import content_hash
from rag.ingest.index import create_collection, open_client, upsert_chunks
from rag.models import Chunk
from rag.retrieve.sparse import SparseIndex, tokenize


def make_chunk(index: int, text: str, section: str | None = None, source: str = "a.md") -> Chunk:
    return Chunk(
        f"headers:{source}:{index}",
        text,
        source,
        section,
        None,
        index,
        "headers",
        content_hash(text),
    )


CHUNKS = [
    make_chunk(0, "Set max_retries to control how often a request is retried."),
    make_chunk(1, "Retries use exponential backoff. The max delay is capped."),
    make_chunk(2, "Change server.port to listen somewhere else.", section="Server"),
    make_chunk(3, "The server returns ERR-429 when you send too many requests."),
    make_chunk(4, "Logs are written to standard error.", section="Observability > Logging"),
    make_chunk(5, "Installation needs a recent Python."),
]


def ids(results) -> list[str]:
    return [result.chunk.id for result in results]


def test_identifiers_stay_whole() -> None:
    tokens = tokenize("Set max_retries in server.port for ERR-429")

    assert tokens == ["set", "max_retries", "in", "server.port", "for", "err-429"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Use `root_path`.", ["use", "root_path"]),  # a final full stop is not part of a token
        ("--root-path /api/v1", ["root-path", "api", "v1"]),
        ("app.state.db_url=None", ["app.state.db_url", "none"]),
        ("__init__ and a..b -x-", ["__init__", "and", "a", "b", "x"]),
        ("retries retry Retrying", ["retries", "retry", "retrying"]),  # no stemming
        ("!? ()", []),
    ],
)
def test_tokenize(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


@pytest.mark.parametrize(
    ("question", "best"),
    [
        ("what does max_retries do", "headers:a.md:0"),
        ("SERVER.PORT", "headers:a.md:2"),
        ("err-429", "headers:a.md:3"),
    ],
)
def test_exact_identifier_ranks_first(question: str, best: str) -> None:
    assert ids(SparseIndex(CHUNKS).search(question, k=3))[0] == best


def test_section_and_source_are_searchable() -> None:
    index = SparseIndex(CHUNKS + [make_chunk(0, "Nothing else here.", source="deploy-notes.md")])

    assert ids(index.search("observability", k=5)) == ["headers:a.md:4"]
    assert ids(index.search("deploy-notes.md", k=5)) == ["headers:deploy-notes.md:0"]


def test_only_matching_chunks_are_returned_with_ranks() -> None:
    results = SparseIndex(CHUNKS).search("server", k=10)

    assert sorted(ids(results)) == ["headers:a.md:2", "headers:a.md:3"]
    assert [r.ranks for r in results] == [{"sparse": 1}, {"sparse": 2}]
    assert results[0].score >= results[1].score > 0


def test_returns_at_most_k() -> None:
    assert len(SparseIndex(CHUNKS).search("the server retries logs python", k=2)) == 2


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_one_is_rejected(k: int) -> None:
    # Before this check, k=-1 quietly dropped the last match instead of failing.
    with pytest.raises(ValueError, match="at least 1"):
        SparseIndex(CHUNKS).search("server", k=k)


@pytest.mark.parametrize("question", ["zebra", "", "?!"])
def test_no_match_gives_no_results(question: str) -> None:
    assert SparseIndex(CHUNKS).search(question, k=5) == []


def test_match_is_kept_when_bm25_scores_it_zero() -> None:
    # A word in exactly half the documents has an inverse document frequency of zero.
    index = SparseIndex([make_chunk(0, "apple"), make_chunk(1, "banana")])

    [result] = index.search("apple", k=5)

    assert (result.chunk.id, result.score) == ("headers:a.md:0", 0.0)


def test_ties_do_not_depend_on_input_order() -> None:
    chunks = [make_chunk(i, "same words here") for i in range(4)]

    forward = SparseIndex(chunks).search("words", k=4)
    backward = SparseIndex(chunks[::-1]).search("words", k=4)

    assert ids(forward) == ids(backward) == [f"headers:a.md:{i}" for i in range(4)]


def test_empty_index() -> None:
    index = SparseIndex([])

    assert len(index) == 0
    assert index.search("anything", k=5) == []


@pytest.mark.parametrize("strategy", ["fixed", "headers"])
def test_document_count_matches_the_collection(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, strategy: str
) -> None:
    caplog.set_level(logging.INFO)
    client = open_client(tmp_path / "chroma")
    collection = create_collection(client, strategy)
    upsert_chunks(client, collection, CHUNKS, [[1.0, float(i)] for i in range(len(CHUNKS))])

    index = SparseIndex.from_collection(collection)

    assert len(index) == collection.count() == len(CHUNKS)
    [result] = index.search("observability", k=5)
    assert result.chunk == CHUNKS[4]
    assert "Built BM25 index over 6 documents in " in caplog.text


def test_builds_from_an_empty_collection(tmp_path: Path) -> None:
    collection = create_collection(open_client(tmp_path / "chroma"), "headers")

    assert len(SparseIndex.from_collection(collection)) == 0
