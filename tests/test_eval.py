from datetime import datetime
from pathlib import Path

import pytest

from rag.config import load_config
from rag.eval.metrics import score_question, summarize, summarize_by_type
from rag.eval.questions import Evidence, Question
from rag.eval.runner import (
    EndToEndRow,
    end_to_end_summary,
    run_end_to_end,
    run_matrix,
    suggest_threshold,
    write_results,
)
from rag.models import Answer, Chunk, ScoredChunk
from rag.retrieve.pipeline import RetrievalResult


def sc(source: str, text: str) -> ScoredChunk:
    return ScoredChunk(Chunk("id", text, source, None, None, 0, "fixed", "h"), 0.5, {})


def q(id: str, type: str, *evidence: tuple[str, str]) -> Question:
    return Question(id, type, f"question {id}", [Evidence(s, c) for s, c in evidence])


A = ("a.md", "read timeout is 30")
B = ("b.md", "max retries is 3")


def ranking(*items: tuple[str, str]) -> list[ScoredChunk]:
    return [sc(src, f"... {text.upper()} ...") for src, text in items]


FILLER = ("z.md", "filler")


def test_hit_and_reciprocal_rank() -> None:
    chunks = ranking(FILLER, FILLER, A)
    score = score_question(q("q1", "lookup", A), chunks)
    assert score.hit and score.rr == pytest.approx(1 / 3) and score.evidence_ranks == [3]


def test_wrong_source_or_phrase_does_not_match() -> None:
    chunks = ranking(("other.md", A[1]), ("a.md", "something else"))
    assert not score_question(q("q1", "lookup", A), chunks).hit


def test_relevant_chunk_below_rank_5_is_a_miss() -> None:
    chunks = ranking(*[FILLER] * 5, A)
    score = score_question(q("q1", "lookup", A), chunks)
    assert not score.hit and score.rr == 0.0 and score.evidence_ranks == [None]


def test_multi_section_needs_all_evidence() -> None:
    question = q("q1", "multi_section", A, B)
    partial = score_question(question, ranking(A, FILLER, FILLER))
    assert not partial.hit and partial.rr == 0.0 and partial.evidence_ranks == [1, None]

    full = score_question(question, ranking(A, FILLER, B))
    assert full.hit and full.rr == pytest.approx(1 / 3)


def test_unanswerable_cannot_be_scored() -> None:
    with pytest.raises(ValueError):
        score_question(q("q1", "unanswerable"), [])


def test_summaries() -> None:
    scores = [
        score_question(q("q1", "lookup", A), ranking(A)),  # hit, rr 1
        score_question(q("q2", "lookup", A), ranking(FILLER, A)),  # hit, rr 0.5
        score_question(q("q3", "keyword", A), ranking(FILLER)),  # miss
        score_question(q("q4", "keyword", A), ranking(FILLER, FILLER, FILLER, A)),  # rr 0.25
    ]
    total = summarize(scores)
    assert (total.hit, total.mrr, total.count) == (0.75, pytest.approx(0.4375), 4)
    by_type = summarize_by_type(scores)
    assert by_type["lookup"].mrr == 0.75 and by_type["keyword"].hit == 0.5
    assert summarize([]).count == 0


class FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, bool | None]] = []

    def retrieve(self, question, mode, strategy, rerank=None):
        self.calls.append((question, mode, strategy, rerank))
        return RetrievalResult(ranking(A), 0.9)


def test_matrix_runs_18_settings_on_answerable_questions_only() -> None:
    retriever = FakeRetriever()
    questions = [q("q1", "lookup", A), q("q2", "unanswerable")]
    runs = run_matrix(retriever, questions)

    assert len(runs) == 18
    assert len({(r.strategy, r.mode, r.rerank) for r in runs}) == 18
    assert len(retriever.calls) == 18  # one answerable question per setting
    assert all(r.overall.hit == 1.0 for r in runs)


@pytest.mark.parametrize(
    ("answerable", "unanswerable", "expected"),
    [
        ([0.9, 0.8], [0.1, 0.2], 0.5),  # clean split: midpoint of 0.2 and 0.8
        ([0.9, 0.2], [0.1, 0.5], None),  # overlap: just must be one of the candidates
        ([], [0.1], None),
    ],
)
def test_suggest_threshold(answerable, unanswerable, expected) -> None:
    result = suggest_threshold(answerable, unanswerable)
    if expected is not None:
        assert result == pytest.approx(expected)
    elif answerable:
        assert result is not None


def test_suggest_threshold_prefers_fewer_false_refusals_on_ties() -> None:
    # Either 0.4 or 0.6 gets 3 of 4 right; the lower one refuses fewer answerable questions.
    assert suggest_threshold([0.5, 0.7], [0.3, 0.6]) == pytest.approx(0.4)


def test_end_to_end_counts() -> None:
    config = load_config(Path("config.yaml"))
    questions = [q("q1", "lookup", A), q("q2", "lookup", A), q("q3", "unanswerable")]
    replies = {
        "question q1": Answer("It is 30 [1].", [], [], 0.9, "answered", []),
        "question q2": Answer("It is 30.", [], [], 0.2, "insufficient_context", []),
        "question q3": Answer(
            "It is 30.", [], [], 0.5, "answered", ["the answer has no citations"]
        ),
    }
    rows = run_end_to_end(config, questions, lambda question: replies[question])
    summary = end_to_end_summary(rows)

    assert summary["unanswerable_refused"] == 0 and summary["unanswerable_total"] == 1
    assert summary["false_refusals"] == 1
    assert summary["answered_without_citation"] == 0  # only answerable questions are counted
    assert [r.cited for r in rows] == [True, False, False]
    assert [r.warnings for r in rows] == [[], [], ["the answer has no citations"]]
    assert summary["citation_warnings"] == 1
    assert [r.composite for r in rows] == [None, None, None]


def test_end_to_end_row_uses_retrieval_confidence_for_the_threshold() -> None:
    breakdown = {"retrieval": 0.8, "citation_coverage": 0.0, "completeness": 0.0, "composite": 0.4}
    reply = Answer("It is 30.", [], [], 0.4, "answered", [], breakdown)

    rows = run_end_to_end(
        load_config(Path("config.yaml")), [q("q1", "lookup", A)], lambda question: reply
    )

    assert (rows[0].confidence, rows[0].composite) == (0.8, 0.4)


def test_end_to_end_without_reranker_has_no_confidence_or_threshold(tmp_path: Path) -> None:
    breakdown = {"citation_coverage": 1.0, "completeness": 1.0, "composite": 1.0}
    replies = {
        "question q1": Answer("It is 30 [1].", [], [], 1.0, "answered", [], breakdown),
        "question q2": Answer("I don't know.", [], [], 0.0, "insufficient_context", []),
    }
    config = load_config(Path("config.yaml"))

    rows = run_end_to_end(
        config,
        [q("q1", "lookup", A), q("q2", "unanswerable")],
        lambda question: replies[question],
    )
    _, markdown = write_results(
        tmp_path, run_matrix(FakeRetriever(), []), rows, config, datetime(2026, 1, 2)
    )

    assert [r.confidence for r in rows] == [None, None]
    assert end_to_end_summary(rows)["suggested_min_confidence"] is None
    assert "| q1 | lookup | answered | n/a | 1.00 |" in markdown


def test_failed_llm_call_is_recorded_not_raised() -> None:
    from rag.generate.llm import LLMError

    def boom(question: str) -> Answer:
        raise LLMError("down")

    rows = run_end_to_end(load_config(Path("config.yaml")), [q("q1", "lookup", A)], boom)
    assert rows[0].status is None and end_to_end_summary(rows)["failed"] == ["q1"]


def test_write_results(tmp_path: Path) -> None:
    config = load_config(Path("config.yaml"))
    runs = run_matrix(FakeRetriever(), [q("q1", "lookup", A)])
    rows = [EndToEndRow("q1", "lookup", True, "answered", 0.9, True, warnings=["2 sentence(s) x"])]

    path, markdown = write_results(tmp_path, runs, rows, config, datetime(2026, 1, 2, 3, 4, 5))

    assert "| q1 | lookup | answered | 0.90 | - | yes | 2 sentence(s) x |" in markdown
    assert "answers with citation warnings: 1" in markdown
    assert path.name == "20260102-030405.md" and (tmp_path / "20260102-030405.json").exists()
    assert markdown.count("| fixed |") + markdown.count("| headers |") >= 12
    assert "## End to end" in markdown and "one question is worth about" in markdown
    assert path.read_text() == markdown
