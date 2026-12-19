import math
from pathlib import Path

import pytest
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from rag.ingest.chunkers import content_hash
from rag.ingest.embed import EmbedResult
from rag.ingest.index import (
    CollectionNotFoundError,
    create_collection,
    open_client,
    open_collection,
    upsert_chunks,
)
from rag.models import Chunk
from rag.retrieve.dense import dense_search


class FakeEmbedder:
    """Returns a fixed vector for any question, and records what it was asked to embed."""

    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.calls: list[list[str]] = []
        self.cache_flags: list[bool] = []

    def embed(self, texts: list[str], cache: bool = True) -> EmbedResult:
        self.calls.append(list(texts))
        self.cache_flags.append(cache)
        return EmbedResult([self.vector for _ in texts], hits=0, misses=len(texts))


def make_chunk(name: str, section: str | None = None, page: int | None = None) -> Chunk:
    return Chunk(name, f"Text {name}", "a.md", section, page, 0, "headers", content_hash(name))


# At 0, 60, 90 and 180 degrees from the question vector [1, 0].
CHUNKS = {
    "right-angle": (make_chunk("right-angle", page=2), [0.0, 1.0]),
    "same": (make_chunk("same", section="A > B"), [3.0, 0.0]),
    "opposite": (make_chunk("opposite"), [-1.0, 0.0]),
    "sixty": (make_chunk("sixty"), [1.0, math.sqrt(3)]),
}


@pytest.fixture
def client(tmp_path: Path) -> ClientAPI:
    return open_client(tmp_path / "chroma")


@pytest.fixture
def collection(client: ClientAPI) -> Collection:
    collection = create_collection(client, "headers")
    chunks, vectors = zip(*CHUNKS.values(), strict=True)
    upsert_chunks(client, collection, chunks, list(vectors))
    return collection


def test_scores_are_cosine_similarity_in_best_first_order(collection: Collection) -> None:
    results = dense_search("question", collection, FakeEmbedder([1.0, 0.0]), k=4)

    assert [r.chunk.id for r in results] == ["same", "sixty", "right-angle", "opposite"]
    assert [r.score for r in results] == pytest.approx([1.0, 0.5, 0.0, -1.0], abs=1e-6)
    assert [r.ranks for r in results] == [{"dense": rank} for rank in range(1, 5)]


def test_returns_complete_chunks(collection: Collection) -> None:
    results = dense_search("question", collection, FakeEmbedder([1.0, 0.0]), k=4)

    assert all(r.chunk == CHUNKS[r.chunk.id][0] for r in results)


@pytest.mark.parametrize(("k", "expected"), [(1, 1), (2, 2), (10, 4)])
def test_returns_at_most_k(collection: Collection, k: int, expected: int) -> None:
    assert len(dense_search("question", collection, FakeEmbedder([1.0, 0.0]), k)) == expected


def test_embeds_the_question_as_it_is(collection: Collection) -> None:
    embedder = FakeEmbedder([1.0, 0.0])

    dense_search("What is read_timeout?", collection, embedder, k=1)

    assert embedder.calls == [["What is read_timeout?"]]


def test_empty_collection_gives_no_results(client: ClientAPI) -> None:
    empty = create_collection(client, "fixed")

    assert dense_search("question", empty, FakeEmbedder([1.0, 0.0]), k=5) == []


def test_open_collection_reads_an_existing_one(client: ClientAPI, collection: Collection) -> None:
    assert open_collection(client, "headers").count() == 4


def test_open_collection_does_not_create_a_missing_one(client: ClientAPI) -> None:
    with pytest.raises(CollectionNotFoundError, match="rag ingest --strategy fixed"):
        open_collection(client, "fixed")

    assert client.list_collections() == []


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_one_is_rejected(collection: Collection, k: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        dense_search("q", collection, FakeEmbedder([1.0, 0.0]), k)


@pytest.mark.parametrize("cache", [True, False])
def test_question_caching_is_passed_to_the_embedder(collection: Collection, cache: bool) -> None:
    embedder = FakeEmbedder([1.0, 0.0])
    dense_search("q", collection, embedder, 2, cache_question=cache)
    assert embedder.cache_flags == [cache]
