from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from rag.config import RetrievalConfig, load_config
from rag.eval.questions import Evidence, Question
from rag.eval.sweep import (
    build_grid,
    recommended_changes,
    render_sweep,
    run_sweep,
    weights_matter,
    write_sweep,
)
from rag.models import Chunk, ScoredChunk
from rag.retrieve.pipeline import RetrievalResult


@pytest.fixture
def current(config_path: Path) -> RetrievalConfig:
    # The shipped config: k 10 + 10, rerank_candidates 20, weights 0.7 / 0.3, no cap.
    return load_config(config_path).retrieval


def evidence_chunk(found: bool) -> ScoredChunk:
    text = "the timeout is 30 seconds" if found else "nothing useful"
    return ScoredChunk(Chunk("c", text, "a.md", None, None, 0, "headers", "h"), 0.5, {})


class FakeRetriever:
    """Finds a question's evidence when `finds(question_id, settings)` says so."""

    def __init__(self, finds: Callable[[str, RetrievalConfig], bool]) -> None:
        self.finds = finds
        self.calls: list[tuple[str, str, bool]] = []

    def retrieve(self, question, mode, strategy, rerank=None, settings=None) -> RetrievalResult:
        self.calls.append((question, mode, rerank))
        found = self.finds(question, settings)
        return RetrievalResult([evidence_chunk(found)], 0.9)


def dev_questions(count: int = 4) -> list[Question]:
    evidence = [Evidence("a.md", "timeout is 30 seconds")]
    questions = [Question(f"q{i}", "lookup", f"q{i}", evidence, "ref", "dev") for i in range(count)]
    return [*questions, Question("u1", "unanswerable", "u1", [], "ref", "dev")]


def test_weights_matter_only_when_the_reranker_sees_fewer_candidates(
    current: RetrievalConfig,
) -> None:
    assert not weights_matter("hybrid", True, current)  # 20 candidates, all reranked
    assert weights_matter("hybrid", True, replace(current, rerank_candidates=10))
    assert weights_matter("hybrid", False, current)
    assert not weights_matter("dense", False, current)


def test_grid_merges_rows_that_cannot_differ(current: RetrievalConfig) -> None:
    grid, references = build_grid(current)
    assert grid[0].kind == "current" and grid[0].settings == current
    # k 5: 2 rows (every pool holds all 10); k 10: 6 + 2 (rerank 20 sees all 20, and the
    # current settings stand in for one of those); k 20: 6 + 6.
    assert len(grid) == 22
    assert all(g.rerank and g.mode == "hybrid" for g in grid)
    merged = [g for g in grid if not g.weights_matter]
    assert len(merged) == 4  # k 5 and k 10 / rerank 20, each with and without the cap
    assert [(r.mode, r.rerank) for r in references] == [
        (mode, rerank) for mode in ("hybrid", "dense", "sparse") for rerank in (True, False)
    ]


def test_sweep_scores_one_row_per_combination_without_llm(current: RetrievalConfig) -> None:
    retriever = FakeRetriever(lambda q, s: True)
    report = run_sweep(dev_questions(), retriever, "headers", current)
    assert len(report.candidates) == 22 and len(report.references) == 6
    # Only answerable questions, once per row; the fake has no LLM to call.
    assert len(retriever.calls) == (22 + 6) * 4
    assert {question for question, _, _ in retriever.calls} == {"q0", "q1", "q2", "q3"}


def test_sweep_refuses_the_test_split(current: RetrievalConfig) -> None:
    questions = [*dev_questions(), Question("t1", "lookup", "t1", [], "ref", "test")]
    with pytest.raises(ValueError, match="dev split"):
        run_sweep(questions, FakeRetriever(lambda q, s: True), "headers", current)


def test_ties_put_the_current_settings_first_and_keep_them(current: RetrievalConfig) -> None:
    report = run_sweep(dev_questions(), FakeRetriever(lambda q, s: q != "q0"), "headers", current)
    assert report.candidates[0].setting.kind == "current"
    assert report.ties_with_best == 22
    assert report.recommended is None and recommended_changes(report) == {}
    assert "keep the current settings" in render_sweep(report, "headers", "float32")


def test_better_rows_tie_break_on_fewest_changes(current: RetrievalConfig) -> None:
    # Every k=20 row finds q0 too, so they all beat the current settings by one question.
    report = run_sweep(
        dev_questions(),
        FakeRetriever(lambda q, s: q != "q0" or s.k_dense == 20),
        "headers",
        current,
    )
    best = report.recommended
    assert best is not None and best.hits == 4 and report.current.hits == 3
    # k 20 / rerank 20 / weight 0.7 / no cap changes only k_dense and k_sparse.
    assert best.changes == 2
    assert (best.setting.settings.rerank_candidates, best.setting.settings.weight_dense) == (
        20,
        0.7,
    )
    assert recommended_changes(report) == {"k_dense": 20, "k_sparse": 20}
    markdown = render_sweep(report, "headers", "float32")
    assert "adopt row 1" in markdown and "k_dense: 20" in markdown


def test_a_better_mrr_alone_is_not_adopted(current: RetrievalConfig) -> None:
    class RankingRetriever(FakeRetriever):
        def retrieve(self, question, mode, strategy, rerank=None, settings=None):
            chunks = [evidence_chunk(True)]
            if settings.max_per_section == 0:  # the evidence comes second: lower MRR, same hit
                chunks.insert(0, evidence_chunk(False))
            return RetrievalResult(chunks, 0.9)

    report = run_sweep(dev_questions(), RankingRetriever(lambda q, s: True), "headers", current)
    assert report.candidates[0].mrr > report.current.mrr
    assert report.recommended is None


def test_write_sweep_names_the_file(tmp_path: Path) -> None:
    from datetime import datetime

    path = write_sweep(tmp_path / "results", "# table\n", now=datetime(2026, 12, 18, 9, 5, 0))
    assert path.name == "20261218-090500-sweep.md"
    assert path.read_text() == "# table\n"
