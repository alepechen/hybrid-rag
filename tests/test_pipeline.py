import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from rag.config import Config, load_config
from rag.ingest.chunkers import content_hash
from rag.ingest.embed import Embedder, EmbedResult
from rag.ingest.index import CollectionNotFoundError, create_collection, open_client, upsert_chunks
from rag.models import Chunk, ScoredChunk
from rag.retrieve import rerank as rerank_module
from rag.retrieve.pipeline import Retriever, _fuse, cap_per_section, section_key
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
        self.cache_flags: list[bool] = []
        self.closed = False

    def embed(self, texts: list[str], cache: bool = True) -> EmbedResult:
        self.calls += 1
        self.cache_flags.append(cache)
        return EmbedResult([[1.0, 0.0] for _ in texts], hits=0, misses=len(texts))

    def close(self) -> None:
        self.closed = True


class FakeReranker:
    def __init__(self) -> None:
        self.scored: list[list[str]] = []
        self.scores = {text: score for text, _, score in RECORDS.values()}

    def predict(self, pairs: list[tuple[str, str]], **kwargs) -> list[float]:
        # Raw logits, which `rerank` turns back into these probabilities with a sigmoid.
        self.scored.append([text for _, text in pairs])
        return [math.log(self.scores[t] / (1 - self.scores[t])) for _, t in pairs]


@pytest.fixture
def reranker(monkeypatch: pytest.MonkeyPatch) -> FakeReranker:
    fake = FakeReranker()
    monkeypatch.setattr(rerank_module, "load_model", lambda name, revision: fake)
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
    assert result.confidence == pytest.approx(0.99)
    assert result.chunks[1].score == result.chunks[1].ranks["rerank"]
    assert result.chunks[1].score == pytest.approx(0.95)
    assert {"dense", "sparse", "rrf", "rerank"} == result.chunks[1].ranks.keys()


def test_only_rerank_candidates_reach_the_reranker(config: Config, reranker: FakeReranker) -> None:
    config = with_settings(config, rerank_candidates=4)

    with Retriever(config, FakeEmbedder()) as retriever:
        retriever.retrieve(QUESTION, "dense", "headers", rerank=True)

    assert reranker.scored == [[RECORDS[n][0] for n in ["near", "second", "third", "key"]]]


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_without_reranking_the_model_is_never_loaded(
    config: Config, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    def fail(name: str, revision: str) -> None:
        raise AssertionError("--no-rerank must not load the reranker")

    monkeypatch.setattr(rerank_module, "load_model", fail)

    with Retriever(config, FakeEmbedder()) as retriever:
        result = retriever.retrieve(QUESTION, mode, "headers", rerank=False)

    assert len(result.chunks) > 0
    assert result.confidence is None
    assert all("rerank" not in c.ranks for c in result.chunks)


@pytest.mark.parametrize(("configured", "expected_first"), [(True, "far"), (False, "near")])
def test_rerank_defaults_to_the_config(
    config: Config, reranker: FakeReranker, configured: bool, expected_first: str
) -> None:
    config = with_settings(config, use_reranker=configured)

    with Retriever(config, FakeEmbedder()) as retriever:
        result = retriever.retrieve(QUESTION, "dense", "headers")

    assert ids(result)[0] == expected_first


@pytest.mark.parametrize(("rerank", "confidence"), [(True, 0.0), (False, None)])
def test_no_matches_means_no_chunks(
    config: Config, reranker: FakeReranker, rerank: bool, confidence: float | None
) -> None:
    with Retriever(config, FakeEmbedder()) as retriever:
        result = retriever.retrieve("zebra", "sparse", "headers", rerank=rerank)

    assert (result.chunks, result.confidence) == ([], confidence)
    assert reranker.scored == []


def count_bm25_builds(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    builds: list[str] = []
    original = SparseIndex.from_collection

    def counting(collection):
        builds.append(collection.name)
        return original(collection)

    monkeypatch.setattr(SparseIndex, "from_collection", counting)
    return builds


def test_bm25_is_built_once(
    config: Config, reranker: FakeReranker, monkeypatch: pytest.MonkeyPatch
) -> None:
    builds = count_bm25_builds(monkeypatch)

    with Retriever(config, FakeEmbedder()) as retriever:
        for _ in range(3):
            retriever.retrieve(QUESTION, "hybrid", "headers")

    assert builds == ["chunks_headers"]


def test_bm25_is_built_once_when_threads_arrive_together(
    config: Config, reranker: FakeReranker, monkeypatch: pytest.MonkeyPatch
) -> None:
    builds = count_bm25_builds(monkeypatch)

    with Retriever(config, FakeEmbedder()) as retriever, ThreadPoolExecutor(8) as pool:
        results = list(
            pool.map(lambda _: retriever.retrieve(QUESTION, "sparse", "headers"), range(16))
        )

    assert builds == ["chunks_headers"]
    assert len({tuple(ids(result)) for result in results}) == 1


def test_refresh_rebuilds_bm25_after_an_ingest(
    config: Config, reranker: FakeReranker, monkeypatch: pytest.MonkeyPatch
) -> None:
    builds = count_bm25_builds(monkeypatch)

    with Retriever(config, FakeEmbedder()) as retriever:
        retriever.retrieve(QUESTION, "sparse", "headers", rerank=False)
        client = open_client(config.paths.chroma_dir)
        text = "max_retries again."
        extra = Chunk("new", text, "b.md", None, None, 0, "headers", content_hash(text))
        upsert_chunks(client, create_collection(client, "headers"), [extra], [[0.0, 1.0]])
        before = retriever.retrieve(QUESTION, "sparse", "headers", rerank=False)
        retriever.refresh("headers")
        after = retriever.retrieve(QUESTION, "sparse", "headers", rerank=False)

    assert "new" not in ids(before)
    assert "new" in ids(after)
    assert builds == ["chunks_headers", "chunks_headers"]


def test_a_passed_in_embedder_is_left_open(config: Config, reranker: FakeReranker) -> None:
    embedder = FakeEmbedder()
    with Retriever(config, embedder) as retriever:
        retriever.retrieve(QUESTION, "dense", "headers")

    assert not embedder.closed


def test_an_embedder_made_by_the_retriever_is_closed(
    config: Config, reranker: FakeReranker, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedder = FakeEmbedder()
    monkeypatch.setattr(Embedder, "from_config", lambda config: embedder)

    with Retriever(config) as retriever:
        retriever.retrieve(QUESTION, "dense", "headers")

    assert embedder.closed


@pytest.mark.parametrize("cache_questions", [True, False])
def test_question_caching_can_be_turned_off(
    config: Config, reranker: FakeReranker, cache_questions: bool
) -> None:
    embedder = FakeEmbedder()
    with Retriever(config, embedder, cache_questions=cache_questions) as retriever:
        retriever.retrieve(QUESTION, "hybrid", "headers")

    assert embedder.cache_flags == [cache_questions]


def test_fusion_keeps_the_dense_copy_of_a_chunk() -> None:
    def scored(text: str, ranks: dict[str, float]) -> ScoredChunk:
        chunk = Chunk("same-id", text, "a.md", None, None, 0, "headers", content_hash(text))
        return ScoredChunk(chunk, 1.0, ranks)

    [fused] = _fuse(
        [scored("fresh from Chroma", {"dense": 1})],
        [scored("stale BM25 copy", {"sparse": 1})],
        weights={"dense": 0.7, "sparse": 0.3},
        k=60,
    )

    assert fused.chunk.text == "fresh from Chroma"
    assert fused.ranks.keys() == {"dense", "sparse", "rrf"}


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


def located(name: str, section: str | None = None, page: int | None = None, source="a.md"):
    chunk = Chunk(name, name, source, section, page, 0, "headers", name)
    return ScoredChunk(chunk, 0.5, {})


def test_cap_keys_by_section_then_page_and_leaves_bare_chunks_alone() -> None:
    assert section_key(located("x", "A").chunk) == ("a.md", "section", "A")
    assert section_key(located("x", None, 3).chunk) == ("a.md", "page", 3)
    assert section_key(located("x").chunk) is None

    chunks = [
        located("a1", "A"),
        located("a2", "A"),
        located("a3", "A"),
        located("other-file", "A", source="b.md"),
        located("p1", None, 1),
        located("p1b", None, 1),
        located("bare1"),
        located("bare2"),
    ]
    kept = [c.chunk.id for c in cap_per_section(chunks, 1)]
    # One per section and per page; another file's same-named section is its own; bare ones stay.
    assert kept == ["a1", "other-file", "p1", "bare1", "bare2"]
    assert cap_per_section(chunks, 0) == chunks


@pytest.fixture
def sectioned(config: Config) -> Config:
    """The same records, but the reranker's top three share one section."""
    client = open_client(config.paths.chroma_dir)
    collection = create_collection(client, "headers", reset=True)
    sections = {"far": "A", "key": "A", "word": "A"}
    chunks = [
        Chunk(name, text, "a.md", sections.get(name, "B"), None, i, "headers", content_hash(text))
        for i, (name, (text, _, _)) in enumerate(RECORDS.items())
    ]
    vectors = [
        [math.cos(math.radians(angle)), math.sin(math.radians(angle))]
        for _, angle, _ in RECORDS.values()
    ]
    upsert_chunks(client, collection, chunks, vectors)
    return config


def test_section_cap_applies_before_the_cut(sectioned: Config, reranker: FakeReranker) -> None:
    # Reranked: far (A), key (A), word (A), third (B)... With a cap of 2 per section the third
    # A chunk gives way to the best B one, so final_k (3) chunks still come back.
    config = with_settings(sectioned, max_per_section=2)
    with Retriever(config, embedder=FakeEmbedder()) as retriever:
        result = retriever.retrieve(QUESTION, "hybrid", "headers")
    assert ids(result) == ["far", "key", "third"]
    assert result.confidence == pytest.approx(0.99)
    assert result.reranked is not None and [c.chunk.id for c in result.reranked][:3] == [
        "far",
        "key",
        "word",
    ]


def test_section_cap_without_reranking(sectioned: Config, reranker: FakeReranker) -> None:
    config = with_settings(sectioned, max_per_section=1, rerank_candidates=6, final_k=3)
    with Retriever(config, embedder=FakeEmbedder()) as retriever:
        result = retriever.retrieve(QUESTION, "dense", "headers", rerank=False)
    # Dense order: near, second, third (B), key, word, far (A): one per section.
    assert ids(result) == ["near", "key"]
    assert result.reranked is None


def test_settings_override_one_call_only(config: Config, reranker: FakeReranker) -> None:
    override = replace(config.retrieval, final_k=1)
    with Retriever(config, embedder=FakeEmbedder()) as retriever:
        assert len(retriever.retrieve(QUESTION, "hybrid", "headers", settings=override).chunks) == 1
        assert len(retriever.retrieve(QUESTION, "hybrid", "headers").chunks) == 3


def test_result_carries_candidates_and_stage_timings(
    config: Config, reranker: FakeReranker
) -> None:
    with Retriever(config, embedder=FakeEmbedder()) as retriever:
        hybrid = retriever.retrieve(QUESTION, "hybrid", "headers")
        sparse = retriever.retrieve(QUESTION, "sparse", "headers", rerank=False)
    assert set(hybrid.timings) == {"embed", "dense", "sparse", "fusion", "rerank"}
    assert all(seconds >= 0 for seconds in hybrid.timings.values())
    assert set(sparse.timings) == {"sparse"}
    assert {c.chunk.id for c in hybrid.candidates} == set(RECORDS)


def test_timings_are_not_shared_between_threads(config: Config, reranker: FakeReranker) -> None:
    with Retriever(config, embedder=FakeEmbedder()) as retriever:
        retriever.retrieve(QUESTION, "hybrid", "headers")  # build BM25 and load the model first
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(
                pool.map(lambda _: retriever.retrieve(QUESTION, "hybrid", "headers"), range(8))
            )
    assert len({id(r.timings) for r in results}) == 8
    assert all(set(r.timings) == {"embed", "dense", "sparse", "fusion", "rerank"} for r in results)


def test_rerank_cache_scores_each_pair_once(config: Config, reranker: FakeReranker) -> None:
    cache: dict[tuple[str, str], float] = {}
    with Retriever(config, embedder=FakeEmbedder(), rerank_cache=cache) as retriever:
        first = retriever.retrieve(QUESTION, "hybrid", "headers")
        second = retriever.retrieve(QUESTION, "hybrid", "headers")
    assert len(reranker.scored) == 1
    assert ids(first) == ids(second)
    assert len(cache) == len(RECORDS)
