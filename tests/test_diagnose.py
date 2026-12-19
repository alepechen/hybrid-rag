from dataclasses import replace
from pathlib import Path

import pytest

from rag.config import RetrievalConfig, load_config
from rag.eval.diagnose import (
    FOUND,
    FUSION,
    NEITHER,
    RERANKING,
    SECTION_CAP,
    diagnose_result,
    render_diagnose,
    run_diagnose,
)
from rag.eval.questions import Evidence, Question
from rag.models import Chunk, ScoredChunk
from rag.retrieve.pipeline import RetrievalResult

QUESTION = Question("q1", "keyword", "q?", [Evidence("a.md", "the needle is here")], "ref", "dev")


def chunk(name: str, ranks: dict[str, float], section: str = "S") -> ScoredChunk:
    text = "so the needle is here" if name == "needle" else f"filler {name}"
    return ScoredChunk(Chunk(name, text, "a.md", section, None, 0, "headers", name), 0.5, ranks)


@pytest.fixture
def settings(config_path: Path) -> RetrievalConfig:
    return replace(load_config(config_path).retrieval, rerank_candidates=3, final_k=2)


def verdict(result: RetrievalResult, settings: RetrievalConfig, rerank: bool = True) -> str:
    [row] = diagnose_result(QUESTION, result, settings, rerank)
    return row.verdict


def test_found(settings: RetrievalConfig) -> None:
    needle = chunk("needle", {"dense": 4, "sparse": 1})
    result = RetrievalResult([needle], 0.9, candidates=[needle], reranked=[needle])
    [row] = diagnose_result(QUESTION, result, settings, rerank=True)
    assert (row.verdict, row.dense, row.sparse, row.fused, row.final) == (FOUND, 4, 1, 1, 1)


def test_found_by_neither(settings: RetrievalConfig) -> None:
    other = chunk("a", {"dense": 1})
    result = RetrievalResult([other], 0.9, candidates=[other], reranked=[other])
    assert verdict(result, settings) == NEITHER


def test_lost_in_fusion_below_the_reranker_pool(settings: RetrievalConfig) -> None:
    others = [chunk(n, {"dense": i}) for i, n in enumerate("abc", start=1)]
    candidates = [*others, chunk("needle", {"sparse": 9})]  # fused rank 4 > pool of 3
    result = RetrievalResult(others[:2], 0.9, candidates=candidates, reranked=others)
    assert verdict(result, settings) == FUSION


def test_lost_in_fusion_without_reranking(settings: RetrievalConfig) -> None:
    others = [chunk(n, {"dense": i}) for i, n in enumerate("ab", start=1)]
    candidates = [*others, chunk("needle", {"sparse": 3})]
    result = RetrievalResult(others, None, candidates=candidates)
    assert verdict(result, settings, rerank=False) == FUSION


def test_lost_in_reranking(settings: RetrievalConfig) -> None:
    a, b, needle = chunk("a", {"dense": 1}), chunk("b", {"dense": 2}), chunk("needle", {"dense": 3})
    result = RetrievalResult([a, b], 0.9, candidates=[needle, a, b], reranked=[a, b, needle])
    [row] = diagnose_result(QUESTION, result, settings, rerank=True)
    assert (row.verdict, row.fused, row.reranked, row.final) == (RERANKING, 1, 3, None)


def test_lost_to_section_cap(settings: RetrievalConfig) -> None:
    capped = replace(settings, max_per_section=1)
    a = chunk("a", {"dense": 1}, section="S")
    needle = chunk("needle", {"dense": 2}, section="S")
    b = chunk("b", {"dense": 3}, section="T")
    result = RetrievalResult([a, b], 0.9, candidates=[a, needle, b], reranked=[a, needle, b])
    assert verdict(result, capped) == SECTION_CAP


def test_run_diagnose_is_dev_only_and_renders(settings: RetrievalConfig) -> None:
    needle = chunk("needle", {"dense": 1})

    class Fake:
        def retrieve(self, question, mode, strategy, rerank=None, settings=None):
            assert mode == "hybrid"
            return RetrievalResult([needle], 0.9, candidates=[needle], reranked=[needle])

    unanswerable = Question("u1", "unanswerable", "u?", [], "ref", "dev")
    rows = run_diagnose([QUESTION, unanswerable], Fake(), "headers", settings)
    assert [r.verdict for r in rows] == [FOUND]
    assert "found: 1" in render_diagnose(rows, settings)

    with pytest.raises(ValueError, match="dev split"):
        run_diagnose([replace(QUESTION, split="test")], Fake(), "headers", settings)
