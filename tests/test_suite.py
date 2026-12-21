from pathlib import Path

import pytest

from rag.config import load_config
from rag.eval.judge import Judge
from rag.eval.questions import Evidence, Question
from rag.eval.suite import (
    SuiteRow,
    pick_balanced,
    run_suite,
    summarize_rows,
    write_suite,
)
from rag.models import Answer, Chunk, ScoredChunk
from rag.retrieve.pipeline import RetrievalResult


def chunk(text: str) -> ScoredChunk:
    return ScoredChunk(Chunk("id", text, "a.md", None, None, 0, "headers", "h"), 0.5, {})


class FakeRetriever:
    def retrieve(self, *args: object, **kwargs: object) -> RetrievalResult:
        return RetrievalResult([chunk("The timeout is 30 seconds.")], 0.9)


class ScriptedJudge(Judge):
    """A judge whose correctness scores and citation verdicts are fixed."""

    def __init__(self, scores: list[int], supported: bool = True) -> None:
        self.scores, self.supported = list(scores), supported

    def correctness(self, question: str, reference_answer: str, answer: str) -> int:
        return self.scores.pop(0)

    def faithful(self, answer: str, context_blocks) -> bool:
        return True

    def citation_supported(self, sentence: str, cited_block: str) -> bool:
        return self.supported


def question(id: str, kind: str, answerable: bool = True, split: str = "test") -> Question:
    evidence = [Evidence("a.md", "timeout is 30")] if answerable else []
    return Question(id, kind, f"question {id}", evidence, "reference", split)


def test_suite_scores_answers_and_refusals() -> None:

    def answer_fn(text: str, recorder) -> Answer:
        result = recorder.retrieve(text, "hybrid", "headers")
        if text == "question q2":
            return Answer("I don't know.", [], result.chunks, 0.9, "insufficient_context", [])
        return Answer("It is 30 [1].", [1], result.chunks, 0.9, "answered", [])

    questions = [question("q1", "lookup"), question("q2", "unanswerable", answerable=False)]
    rows = run_suite(questions, FakeRetriever(), answer_fn, ScriptedJudge([2, 2]))

    first, second = rows
    assert (first.hit, first.correctness, first.faithful) == (True, 2, True)
    assert (first.citations_supported, first.citations_total) == (1, 1)
    assert (second.refused, second.hit, second.faithful) == (True, None, None)

    totals = summarize_rows(rows)
    assert totals["hit@5"] == 1.0 and totals["correctness"] == 2.0
    assert totals["correct_refusals"] == "1/1" and totals["false_refusals"] == "0/1"
    assert totals["citation_accuracy"] == 1.0


def test_unsupported_citations_lower_citation_accuracy() -> None:

    def answer_fn(text: str, recorder) -> Answer:
        result = recorder.retrieve(text, "hybrid", "headers")
        return Answer("It is 30 [1].", [1], result.chunks, 0.9, "answered", [])

    rows = run_suite(
        [question("q1", "lookup")], FakeRetriever(), answer_fn, ScriptedJudge([1], False)
    )
    assert summarize_rows(rows)["citation_accuracy"] == 0.0


def test_false_refusal_is_counted() -> None:
    rows = [SuiteRow("q1", "lookup", True, True), SuiteRow("q2", "lookup", True, False)]
    assert summarize_rows(rows)["false_refusals"] == "1/2"


def test_write_suite(config_path: Path, tmp_path: Path) -> None:
    rows = [SuiteRow("q1", "lookup", True, False, hit=True, rr=1.0, correctness=2)]
    path = write_suite(tmp_path / "results", rows, load_config(config_path))
    assert path.name.endswith("-suite.json") and '"by_type"' in path.read_text()


def test_suite_rows_keep_the_answer_text() -> None:

    def answer_fn(text: str, recorder) -> Answer:
        result = recorder.retrieve(text, "hybrid", "headers")
        return Answer("It is 30 [1].", [1], result.chunks, 0.9, "answered", [])

    rows = run_suite([question("q1", "lookup")], FakeRetriever(), answer_fn, ScriptedJudge([2]))
    assert rows[0].answer == "It is 30 [1]."


def test_pick_balanced_covers_types_in_file_order() -> None:
    questions = [question(f"l{i}", "lookup") for i in range(5)]
    questions += [question("k1", "keyword"), question("k2", "keyword")]
    assert [q.id for q in pick_balanced(questions, 4)] == ["l0", "k1", "l1", "k2"]


@pytest.mark.parametrize("flag", ["--suite golden"])
def test_cli_accepts_the_new_flags(flag: str) -> None:
    from rag.cli import build_parser

    assert build_parser().parse_args(["eval", *flag.split()])


def test_retrieval_only_rows_count_in_hit_and_mrr() -> None:
    from rag.eval.suite import run_retrieval_suite

    questions = [question("q1", "lookup"), question("q2", "unanswerable", answerable=False)]
    rows = run_retrieval_suite(questions, FakeRetriever(), "hybrid", "headers")
    assert all(r.retrieval_only and r.refused is None for r in rows)
    totals = summarize_rows(rows)
    assert totals["failed"] == 0
    assert totals["hit@5"] == 1.0 and totals["mrr@5"] == 1.0
    assert totals["correct_refusals"] is None and totals["false_refusals"] is None


def test_retrieval_only_render_shows_retrieval_columns(config_path: Path) -> None:
    from rag.eval.suite import render_suite, run_retrieval_suite

    rows = run_retrieval_suite([question("q1", "lookup")], FakeRetriever(), "hybrid", "headers")
    table = render_suite(rows, load_config(config_path), "test")
    assert "split test / retrieval only" in table
    assert "correctness" not in table and "Failed" not in table


def test_an_api_timeout_fails_one_question_not_the_run() -> None:
    import httpx
    import openai

    def answer_fn(text: str, recorder) -> Answer:
        if text == "question q1":
            raise openai.APITimeoutError(request=httpx.Request("POST", "https://test.invalid"))
        result = recorder.retrieve(text, "hybrid", "headers")
        return Answer("It is 30 [1].", [1], result.chunks, 0.9, "answered", [])

    questions = [question("q1", "lookup"), question("q2", "lookup")]
    rows = run_suite(questions, FakeRetriever(), answer_fn, ScriptedJudge([2]))
    assert rows[0].refused is None and "timed out" in (rows[0].error or "")
    assert rows[1].correctness == 2
    assert summarize_rows(rows)["failed"] == 1


def _status_error(code: int):
    import httpx
    import openai

    request = httpx.Request("POST", "https://test.invalid")
    response = httpx.Response(code, request=request)
    cls = openai.AuthenticationError if code == 401 else openai.InternalServerError
    return cls("failed", response=response, body=None)


def test_an_error_retrying_cannot_fix_stops_the_run() -> None:
    import openai

    def answer_fn(text: str, recorder) -> Answer:
        raise _status_error(401)

    rows: list[SuiteRow] = []
    with pytest.raises(openai.AuthenticationError):
        run_suite(
            [question("q1", "lookup")], FakeRetriever(), answer_fn, ScriptedJudge([]), rows=rows
        )
    assert rows == []


def test_a_bad_judge_key_stops_the_run_too() -> None:
    import openai

    class BrokenJudge(ScriptedJudge):
        def correctness(self, question: str, reference_answer: str, answer: str) -> int:
            raise _status_error(401)

    def answer_fn(text: str, recorder) -> Answer:
        result = recorder.retrieve(text, "hybrid", "headers")
        return Answer("It is 30 [1].", [1], result.chunks, 0.9, "answered", [])

    with pytest.raises(openai.AuthenticationError):
        run_suite([question("q1", "lookup")], FakeRetriever(), answer_fn, BrokenJudge([]))


def test_a_temporary_server_error_is_one_questions_failure() -> None:

    def answer_fn(text: str, recorder) -> Answer:
        raise _status_error(503)

    rows = run_suite([question("q1", "lookup")], FakeRetriever(), answer_fn, ScriptedJudge([]))
    assert rows[0].error and rows[0].correctness is None


def test_failures_in_a_row_abort_and_keep_the_finished_rows() -> None:
    from rag.eval.suite import MAX_CONSECUTIVE_FAILURES, SuiteAborted

    def answer_fn(text: str, recorder) -> Answer:
        if text == "question q0":
            result = recorder.retrieve(text, "hybrid", "headers")
            return Answer("It is 30 [1].", [1], result.chunks, 0.9, "answered", [])
        raise _status_error(503)

    questions = [question(f"q{i}", "lookup") for i in range(MAX_CONSECUTIVE_FAILURES + 3)]
    rows: list[SuiteRow] = []
    with pytest.raises(SuiteAborted, match="in a row"):
        run_suite(questions, FakeRetriever(), answer_fn, ScriptedJudge([2]), rows=rows)
    assert len(rows) == 1 + MAX_CONSECUTIVE_FAILURES
    assert rows[0].correctness == 2


def test_a_success_resets_the_failure_streak() -> None:
    from rag.eval.suite import MAX_CONSECUTIVE_FAILURES

    calls = {"n": 0}

    def answer_fn(text: str, recorder) -> Answer:
        calls["n"] += 1
        if calls["n"] % MAX_CONSECUTIVE_FAILURES:  # fails until every Nth call
            raise _status_error(503)
        result = recorder.retrieve(text, "hybrid", "headers")
        return Answer("It is 30 [1].", [1], result.chunks, 0.9, "answered", [])

    questions = [question(f"q{i}", "lookup") for i in range(MAX_CONSECUTIVE_FAILURES * 2)]
    rows = run_suite(questions, FakeRetriever(), answer_fn, ScriptedJudge([2, 2]))
    assert len(rows) == len(questions)


def test_a_cut_off_reply_keeps_its_retrieval_score_and_counts_as_wrong() -> None:
    from rag.generate.llm import LLMError

    def answer_fn(text: str, recorder) -> Answer:
        recorder.retrieve(text, "hybrid", "headers")
        raise LLMError("the reply was cut off at generation.max_tokens")

    rows = run_suite([question("q1", "lookup")], FakeRetriever(), answer_fn, ScriptedJudge([]))
    assert (rows[0].hit, rows[0].rr, rows[0].correctness) == (True, 1.0, 0)
    totals = summarize_rows(rows)
    assert totals["hit@5"] == 1.0 and totals["correctness"] == 0.0
    assert totals["failed"] == 1


def test_write_suite_does_not_overwrite_a_run_from_the_same_second(
    config_path: Path, tmp_path: Path
) -> None:
    from datetime import datetime

    config, now = load_config(config_path), datetime(2026, 1, 2, 3, 4, 5)
    rows = [SuiteRow("q1", "lookup", True, False)]
    first = write_suite(tmp_path, rows, config, now=now)
    second = write_suite(tmp_path, rows, config, now=now)
    assert first != second and first.exists() and second.exists()
    assert first.name.startswith("20260102-030405-") and config.retrieval.mode in first.name


def test_a_failed_question_does_not_pick_up_the_previous_retrieval() -> None:
    from rag.generate.llm import LLMError

    def answer_fn(text: str, retriever) -> Answer:
        if text == "question q1":
            retriever.retrieve(text, "hybrid", "headers")
        raise LLMError("cut off")  # q2 fails before it retrieves anything

    rows = run_suite(
        [question("q1", "lookup"), question("q2", "lookup")],
        FakeRetriever(),
        answer_fn,
        ScriptedJudge([]),
    )
    assert rows[0].hit is True and rows[1].hit is None
