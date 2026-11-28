from pathlib import Path

import pytest
from chromadb.api import ClientAPI

from rag.ingest.chunkers import content_hash
from rag.ingest.index import (
    create_collection,
    open_client,
    to_chunk,
    to_metadata,
    upsert_chunks,
)
from rag.models import Chunk


def make_chunk(index: int, section: str | None = "A > B", page: int | None = None) -> Chunk:
    text = f"Body number {index}"
    return Chunk(
        f"headers:a.md:{index}", text, "a.md", section, page, index, "headers", content_hash(text)
    )


@pytest.fixture
def client(tmp_path: Path) -> ClientAPI:
    return open_client(tmp_path / "chroma")


def stored_chunks(collection) -> dict[str, Chunk]:
    records = collection.get(include=["documents", "metadatas"])
    return {
        chunk_id: to_chunk(chunk_id, document, metadata)
        for chunk_id, document, metadata in zip(
            records["ids"], records["documents"], records["metadatas"], strict=True
        )
    }


@pytest.mark.parametrize(("section", "page"), [("A > B", None), (None, 3), (None, None)])
def test_metadata_round_trip(section: str | None, page: int | None) -> None:
    chunk = make_chunk(0, section, page)

    metadata = to_metadata(chunk)

    assert None not in metadata.values()
    assert to_chunk(chunk.id, chunk.text, metadata) == chunk


def test_metadata_fields_and_none_placeholders() -> None:
    chunk = make_chunk(2, section=None, page=None)

    assert to_metadata(chunk) == {
        "source": "a.md",
        "section": "",
        "page": -1,
        "chunk_index": 2,
        "strategy": "headers",
        "char_count": len("Body number 2"),
        "content_hash": chunk.content_hash,
    }


def test_chunks_come_back_unchanged_from_chroma(client: ClientAPI) -> None:
    chunks = [make_chunk(0), make_chunk(1, None, 2), make_chunk(2, None, None)]
    collection = create_collection(client, "headers")

    upsert_chunks(client, collection, chunks, [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    assert collection.name == "chunks_headers"
    assert stored_chunks(collection) == {chunk.id: chunk for chunk in chunks}
    # The stored document is the raw text, without the source and section prefix.
    assert collection.get(ids=[chunks[0].id])["documents"] == ["Body number 0"]


def test_collection_uses_cosine_distance(client: ClientAPI) -> None:
    collection = create_collection(client, "headers")
    upsert_chunks(client, collection, [make_chunk(0), make_chunk(1)], [[1.0, 0.0], [0.0, 1.0]])

    result = collection.query(query_embeddings=[[5.0, 0.0]], n_results=2)

    assert collection.metadata == {"hnsw:space": "cosine"}
    # Cosine ignores vector length: same direction is 0, a right angle is 1.
    assert result["distances"][0] == pytest.approx([0.0, 1.0])


def test_upserting_twice_keeps_ids_and_count(client: ClientAPI) -> None:
    chunks = [make_chunk(0), make_chunk(1)]
    for _ in range(2):
        collection = create_collection(client, "headers")
        upsert_chunks(client, collection, chunks, [[1.0, 0.0], [0.0, 1.0]])

    assert collection.count() == 2
    assert sorted(collection.get()["ids"]) == [chunk.id for chunk in chunks]


def test_reset_clears_only_this_strategy(client: ClientAPI) -> None:
    for strategy in ("headers", "fixed"):
        collection = create_collection(client, strategy)
        upsert_chunks(client, collection, [make_chunk(0)], [[1.0, 0.0]])

    assert create_collection(client, "headers", reset=True).count() == 0
    assert create_collection(client, "fixed").count() == 1


def test_reset_works_when_there_is_no_collection(client: ClientAPI) -> None:
    assert create_collection(client, "headers", reset=True).count() == 0


def test_data_persists_on_disk(tmp_path: Path) -> None:
    first = open_client(tmp_path / "chroma")
    upsert_chunks(first, create_collection(first, "headers"), [make_chunk(0)], [[1.0, 0.0]])

    reopened = create_collection(open_client(tmp_path / "chroma"), "headers")

    assert stored_chunks(reopened) == {"headers:a.md:0": make_chunk(0)}


def test_large_input_is_split_into_batches(
    client: ClientAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "get_max_batch_size", lambda: 2)
    collection = create_collection(client, "headers")
    chunks = [make_chunk(i) for i in range(5)]

    upsert_chunks(client, collection, chunks, [[1.0, float(i)] for i in range(5)])

    assert stored_chunks(collection) == {chunk.id: chunk for chunk in chunks}


def test_empty_input_and_length_mismatch(client: ClientAPI) -> None:
    collection = create_collection(client, "headers")

    upsert_chunks(client, collection, [], [])
    with pytest.raises(ValueError, match="1 chunks but 0 embeddings"):
        upsert_chunks(client, collection, [make_chunk(0)], [])

    assert collection.count() == 0
