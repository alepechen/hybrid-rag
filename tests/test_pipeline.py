import math
from dataclasses import replace
from pathlib import Path

import pytest

from rag.config import Config, load_config
from rag.ingest.chunkers import content_hash
from rag.ingest.embed import EmbedResult
from rag.ingest.index import CollectionNotFoundError, create_collection, open_client, upsert_chunks
from rag.models import Chunk
from rag.retrieve import rerank as rerank_module
from rag.retrieve.pipeline import Retriever
from rag.retrieve.sparse import SparseIndex

QUESTION = "what is max_retries"
# name -> (text, angle from the question vector, reranker score)
RECORDS = {
    "near": ("Nothing in common.", 0, 0.10),
    "second": ("Also unrelated.", 10, 0.20),
    "third": ("More filler.", 20, 0.30),
    "key": ("max_retries limits retries.", 30, 0.95),
    "word": ("This is a note.", 40, 0.40),
    "far": ("Last one.", 50, 0.99),
}


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0
        self.closed = False

    def embed(self, texts: list[str]) -> EmbedResult:
        self.calls += 1
        return EmbedResult([[1.0, 0.0] for _ in texts], hits=0, misses=len(texts))

    def close(self) -> None:
        self.closed = True


class FakeReranker:
    def __init__(self) -> None:
        self.scored: list[list[str]] = []
        self.scores = {text: score for text, _, score in RECORDS.values()}

    def predict(self, pairs: list[tuple[str, str]], **kwargs) -> list[float]:
        self.scored.append([text for _, text in pairs])
        return [self.scores[text] for _, text in pairs]


@pytest.fixture
def reranker(monkeypatch: pytest.MonkeyPatch) -> FakeReranker:
    fake = FakeReranker()
    monkeypatch.setattr(rerank_module, "load_model", lambda name: fake)
    return fake


@pytest.fixture
def config(config_path: Path) -> Config:
    config = load_config(config_path)
    config = replace(config, retrieval=replace(config.retrieval, final_k=3))
    client = open_client(config.paths.chroma_dir)
    collection = create_collection(client, "headers")
    chunks = [
        Chunk(name, text, "a.md", None, None, i, "headers", content_hash(text))
        for i, (name, (text, _, _)) in enumerate(RECORDS.items())
    ]
    vectors = [
        [math.cos(math.radians(angle)), math.sin(math.radians(angle))]
        for _, angle, _ in RECORDS.values()
    ]
    upsert_chunks(client, collection, chunks, vectors)
    return config


def with_settings(config: Config, **changes) -> Config:
    return replace(config, retrieval=replace(config.retrieval, **changes))


def ids(result) -> list[str]:
    return [chunk.chunk.id for chunk in result.chunks]


def test_dense_mode_uses_the_dense_list_as_it_is(config: Config, reranker: FakeReranker) -> None:
    with Retriever(config, FakeEmbedder()) as retriever:
        result = retriever.retrieve(QUESTION, "dense", "headers", rerank=False)

    assert ids(result) == ["near", "second", "third"]
    assert [c.ranks for c in result.chunks] == [{"dense": 1}, {"dense": 2}, {"dense": 3}]
    assert result.chunks[0].score == pytest.approx(1.0)


def test_sparse_mode_embeds_nothing(config: Config, reranker: FakeReranker) -> None:
    embedder = FakeEmbedder()
    with Retriever(config, embedder) as retriever:
        result = retriever.retrieve(QUESTION, "sparse", "headers", rerank=False)

    assert ids(result) == ["key", "word"]  # only chunks sharing a word with the question
    assert [c.ranks for c in result.chunks] == [{"sparse": 1}, {"sparse": 2}]
    assert embedder.calls == 0


def test_dense_mode_builds_no_bm25_index(
    config: Config, reranker: FakeReranker, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(collection):
        raise AssertionError("dense mode must not build BM25")

    monkeypatch.setattr(SparseIndex, "from_collection", fail)

    with Retriever(config, FakeEmbedder()) as retriever:
        retriever.retrieve(QUESTION, "dense", "headers")


def test_hybrid_fuses_both_lists_and_records_every_step(
    config: Config, reranker: FakeReranker
) -> None:
    with Retriever(config, FakeEmbedder()) as retriever:
        result = retriever.retrieve(QUESTION, "hybrid", "headers", rerank=False)

    # `key` is dense 4th and sparse 1st, `word` is dense 5th and sparse 2nd.
    assert ids(result) == ["key", "word", "near"]
    first_score = 0.7 / 64 + 0.3 / 61
    assert result.chunks[0].ranks == {"dense": 4, "sparse": 1, "rrf": pytest.approx(first_score)}
    assert result.chunks[0].score == pytest.approx(first_score)
    assert result.chunks[2].ranks == {"dense": 1, "rrf": pytest.approx(0.7 / 61)}


def test_reranking_sets_the_order_and_confidence(config: Config, reranker: FakeReranker) -> None:
    with Retriever(config, FakeEmbedder()) as retriever:
        result = retriever.retrieve(QUESTION, "hybrid", "headers", rerank=True)

    assert ids(result) == ["far", "key", "word"]
    assert result.confidence == 0.99
    assert result.chunks[1].score == result.chunks[1].ranks["rerank"] == 0.95
    assert {"dense", "sparse", "rrf", "rerank"} == result.chunks[1].ranks.keys()


def test_only_rerank_candidates_reach_the_reranker(config: Config, reranker: FakeReranker) -> None:
    config = with_settings(config, rerank_candidates=4)

    with Retriever(config, FakeEmbedder()) as retriever:
        retriever.retrieve(QUESTION, "dense", "headers", rerank=True)

    assert reranker.scored == [[RECORDS[n][0] for n in ["near", "second", "third", "key"]]]


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_without_reranking_confidence_comes_from_the_returned_chunks(
    config: Config, reranker: FakeReranker, mode: str
) -> None:
    with Retriever(config, FakeEmbedder()) as retriever:
        result = retriever.retrieve(QUESTION, mode, "headers", rerank=False)

    # Only the returned chunks are scored. The best of them need not be the first.
    assert reranker.scored == [[c.chunk.text for c in result.chunks]]
    assert result.confidence == max(reranker.scores[c.chunk.text] for c in result.chunks)
    assert all("rerank" not in c.ranks for c in result.chunks)


@pytest.mark.parametrize(("configured", "expected_first"), [(True, "far"), (False, "near")])
def test_rerank_defaults_to_the_config(
    config: Config, reranker: FakeReranker, configured: bool, expected_first: str
) -> None:
    config = with_settings(config, use_reranker=configured)

    with Retriever(config, FakeEmbedder()) as retriever:
        result = retriever.retrieve(QUESTION, "dense", "headers")

    assert ids(result)[0] == expected_first


@pytest.mark.parametrize("rerank", [True, False])
def test_no_matches_means_zero_confidence(
    config: Config, reranker: FakeReranker, rerank: bool
) -> None:
    with Retriever(config, FakeEmbedder()) as retriever:
        result = retriever.retrieve("zebra", "sparse", "headers", rerank=rerank)

    assert (result.chunks, result.confidence) == ([], 0.0)
    assert reranker.scored == []


def test_bm25_is_built_once_and_embedder_is_closed(
    config: Config, reranker: FakeReranker, monkeypatch: pytest.MonkeyPatch
) -> None:
    builds: list[str] = []
    original = SparseIndex.from_collection

    def counting(collection):
        builds.append(collection.name)
        return original(collection)

    monkeypatch.setattr(SparseIndex, "from_collection", counting)
    embedder = FakeEmbedder()

    with Retriever(config, embedder) as retriever:
        for _ in range(3):
            retriever.retrieve(QUESTION, "hybrid", "headers")

    assert builds == ["chunks_headers"]
    assert embedder.closed


@pytest.mark.parametrize(
    ("mode", "strategy", "error", "message"),
    [
        ("magic", "headers", ValueError, "mode must be"),
        ("dense", "magic", ValueError, "strategy must be"),
        ("dense", "fixed", CollectionNotFoundError, "rag ingest --strategy fixed"),
    ],
)
def test_bad_requests_give_clear_errors(
    config: Config, mode: str, strategy: str, error: type[Exception], message: str
) -> None:
    with Retriever(config, FakeEmbedder()) as retriever, pytest.raises(error, match=message):
        retriever.retrieve(QUESTION, mode, strategy)
