from types import SimpleNamespace

import pytest
from torch import nn

from rag.ingest.chunkers import content_hash
from rag.models import Chunk, ScoredChunk
from rag.retrieve import rerank as rerank_module
from rag.retrieve.rerank import load_model, rerank


class FakeModel:
    """Stands in for `CrossEncoder`: looks up each chunk's score and records the calls."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[tuple[list[tuple[str, str]], dict]] = []

    def predict(self, pairs: list[tuple[str, str]], **kwargs) -> list[float]:
        self.calls.append((pairs, kwargs))
        return [self.scores[text] for _, text in pairs]


def candidate(text: str, rank: int) -> ScoredChunk:
    chunk = Chunk(text, text, "a.md", "Section", None, rank, "headers", content_hash(text))
    return ScoredChunk(chunk=chunk, score=1 / rank, ranks={"dense": rank})


CANDIDATES = [candidate(text, rank) for rank, text in enumerate("abcd", start=1)]
SCORES = {"a": 0.2, "b": 0.9, "c": 0.5, "d": 0.99}


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    fake = FakeModel(SCORES)
    monkeypatch.setattr(rerank_module, "load_model", lambda name: fake)
    return fake


def test_reorders_by_score_and_keeps_final_k(model: FakeModel) -> None:
    result = rerank("q", CANDIDATES, "m", max_candidates=20, final_k=2)

    assert [c.chunk.text for c in result.chunks] == ["d", "b"]
    assert [c.score for c in result.chunks] == [0.99, 0.9]
    assert result.confidence == 0.99


def test_keeps_earlier_ranks_and_adds_the_rerank_score(model: FakeModel) -> None:
    result = rerank("q", CANDIDATES, "m", max_candidates=20, final_k=2)

    assert [c.ranks for c in result.chunks] == [
        {"dense": 4, "rerank": 0.99},
        {"dense": 2, "rerank": 0.9},
    ]
    assert all(c.ranks == {"dense": i} for i, c in enumerate(CANDIDATES, start=1))


def test_only_the_first_candidates_are_scored(model: FakeModel) -> None:
    result = rerank("q", CANDIDATES, "m", max_candidates=3, final_k=5)

    # `d` would score highest, but it is past the cut-off.
    assert [c.chunk.text for c in result.chunks] == ["b", "c", "a"]
    assert result.confidence == 0.9


def test_scores_raw_text_with_a_sigmoid(model: FakeModel) -> None:
    rerank("the question", CANDIDATES[:2], "m", max_candidates=20, final_k=5)

    [(pairs, kwargs)] = model.calls
    assert pairs == [("the question", "a"), ("the question", "b")]
    assert isinstance(kwargs["activation_fn"], nn.Sigmoid)


def test_equal_scores_keep_their_order(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeModel(dict.fromkeys("abcd", 0.5))
    monkeypatch.setattr(rerank_module, "load_model", lambda name: fake)

    result = rerank("q", CANDIDATES, "m", max_candidates=20, final_k=4)

    assert [c.chunk.text for c in result.chunks] == ["a", "b", "c", "d"]


def test_no_candidates_means_zero_confidence_and_no_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(name: str) -> None:
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(rerank_module, "load_model", fail)

    result = rerank("q", [], "m", max_candidates=20, final_k=5)

    assert (result.chunks, result.confidence) == ([], 0.0)


def test_model_is_loaded_once_per_name_on_cpu_in_float64(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, ...]] = []

    class FakeCrossEncoder:
        def __init__(self, name: str, device: str) -> None:
            events.append(("load", name, device))
            self.model = SimpleNamespace(double=lambda: events.append(("float64", name)))

    monkeypatch.setattr("sentence_transformers.CrossEncoder", FakeCrossEncoder)
    load_model.cache_clear()
    try:
        for name in ["one", "one", "two", "one"]:
            load_model(name)
    finally:
        load_model.cache_clear()

    assert events == [
        ("load", "one", "cpu"),
        ("float64", "one"),
        ("load", "two", "cpu"),
        ("float64", "two"),
    ]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_score_that_is_not_a_number_is_an_error(
    monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    fake = FakeModel({**SCORES, "c": bad})
    monkeypatch.setattr(rerank_module, "load_model", lambda name: fake)

    with pytest.raises(RuntimeError, match="not a number"):
        rerank("q", CANDIDATES, "m", max_candidates=20, final_k=5)
