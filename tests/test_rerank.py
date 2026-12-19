import math
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from rag.ingest.chunkers import content_hash
from rag.models import Chunk, ScoredChunk
from rag.retrieve import rerank as rerank_module
from rag.retrieve.rerank import clear_models, load_model, rerank, sigmoid


def logit(probability: float) -> float:
    """The raw score whose sigmoid is `probability`."""
    return math.log(probability / (1 - probability))


class FakeModel:
    """Stands in for `CrossEncoder`: returns each chunk's raw score and records the calls.

    `nan_in_float32` makes it fail like the real model did on one Mac, until `double()`.
    """

    def __init__(self, scores: dict[str, float], nan_in_float32: bool = False) -> None:
        self.scores = scores
        self.nan_in_float32 = nan_in_float32
        self.calls: list[tuple[list[tuple[str, str]], dict]] = []
        self.model = SimpleNamespace(dtype="torch.float32", double=self._double)

    def _double(self) -> None:
        self.model.dtype = "torch.float64"

    def predict(self, pairs: list[tuple[str, str]], **kwargs) -> list[float]:
        self.calls.append((pairs, kwargs))
        if self.nan_in_float32 and self.model.dtype == "torch.float32":
            return [math.nan for _ in pairs]
        return [kwargs["activation_fn"](self.scores[text]) for _, text in pairs]


def candidate(text: str, rank: int) -> ScoredChunk:
    chunk = Chunk(text, text, "a.md", "Section", None, rank, "headers", content_hash(text))
    return ScoredChunk(chunk=chunk, score=1 / rank, ranks={"dense": rank})


CANDIDATES = [candidate(text, rank) for rank, text in enumerate("abcd", start=1)]
PROBABILITIES = {"a": 0.2, "b": 0.9, "c": 0.5, "d": 0.99}
RAW = {text: logit(p) for text, p in PROBABILITIES.items()}


def use_model(monkeypatch: pytest.MonkeyPatch, fake: FakeModel) -> None:
    monkeypatch.setattr(rerank_module, "load_model", lambda name, revision: fake)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    fake = FakeModel(RAW)
    use_model(monkeypatch, fake)
    return fake


def run(candidates=CANDIDATES, max_candidates: int = 20, final_k: int = 5) -> list[ScoredChunk]:
    return rerank("q", candidates, "m", "rev", max_candidates=max_candidates, final_k=final_k)


def test_reorders_by_score_and_keeps_final_k(model: FakeModel) -> None:
    chunks = run(final_k=2)

    assert [c.chunk.text for c in chunks] == ["d", "b"]
    assert [c.score for c in chunks] == pytest.approx([0.99, 0.9])


def test_keeps_earlier_ranks_and_adds_the_rerank_score(model: FakeModel) -> None:
    chunks = run(final_k=2)

    assert [c.ranks for c in chunks] == [
        {"dense": 4, "rerank": pytest.approx(0.99)},
        {"dense": 2, "rerank": pytest.approx(0.9)},
    ]
    assert all(c.ranks == {"dense": i} for i, c in enumerate(CANDIDATES, start=1))


def test_only_the_first_candidates_are_scored(model: FakeModel) -> None:
    chunks = run(max_candidates=3)

    # `d` would score highest, but it is past the cut-off.
    assert [c.chunk.text for c in chunks] == ["b", "c", "a"]


def test_raw_scores_get_our_own_sigmoid(model: FakeModel) -> None:
    rerank("the question", CANDIDATES[:2], "m", "rev", max_candidates=20, final_k=5)

    [(pairs, kwargs)] = model.calls
    assert pairs == [("the question", "a"), ("the question", "b")]
    assert kwargs["activation_fn"](3.5) == 3.5  # the model is asked for raw logits


@pytest.mark.parametrize(
    ("score", "expected"), [(0.0, 0.5), (2.0, 1 / (1 + math.exp(-2))), (-1000.0, 0.0)]
)
def test_sigmoid_is_stable(score: float, expected: float) -> None:
    assert sigmoid(score) == pytest.approx(expected)


def test_equal_scores_keep_their_order(monkeypatch: pytest.MonkeyPatch) -> None:
    use_model(monkeypatch, FakeModel(dict.fromkeys("abcd", 0.0)))

    assert [c.chunk.text for c in run(final_k=4)] == ["a", "b", "c", "d"]


def test_no_candidates_loads_no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(name: str, revision: str) -> None:
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(rerank_module, "load_model", fail)

    assert run(candidates=[]) == []


@pytest.mark.parametrize(("max_candidates", "final_k"), [(0, 5), (20, 0), (-1, 5)])
def test_bad_sizes_are_rejected(model: FakeModel, max_candidates: int, final_k: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        run(max_candidates=max_candidates, final_k=final_k)


def test_nan_in_float32_switches_to_float64_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeModel(RAW, nan_in_float32=True)
    use_model(monkeypatch, fake)

    first = run(final_k=1)
    second = run(final_k=1)

    assert [c.chunk.text for c in first + second] == ["d", "d"]
    assert fake.model.dtype == "torch.float64"
    assert len(fake.calls) == 3  # float32 (NaN), float64 retry, then float64 directly
    assert caplog.text.count("using float64 from now on") == 1


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_score_that_is_not_a_number_is_an_error(
    monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    fake = FakeModel({**RAW, "c": bad})
    fake.model.dtype = "torch.float64"  # nothing left to fall back to
    use_model(monkeypatch, fake)

    with pytest.raises(RuntimeError, match="not a number"):
        run()


def test_model_is_loaded_once_per_name_and_revision_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[tuple[str, str, str]] = []

    class FakeCrossEncoder:
        def __init__(self, name: str, device: str, revision: str) -> None:
            loads.append((name, device, revision))

    monkeypatch.setattr("sentence_transformers.CrossEncoder", FakeCrossEncoder)
    clear_models()
    try:
        # Threads that arrive together must share one load.
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: load_model("one", "r1"), range(16)))
        for name, revision in [("one", "r1"), ("two", "r1"), ("one", "r2")]:
            load_model(name, revision)
    finally:
        clear_models()

    assert loads == [("one", "cpu", "r1"), ("two", "cpu", "r1"), ("one", "cpu", "r2")]
