from pathlib import Path

import pytest

from rag.config import load_config
from rag.eval.judge import Judge
from rag.eval.labels import agreement, collect_labels, judge_agreement, pick_for_labelling
from rag.eval.questions import Evidence, Question
from rag.eval.suite import RecordingRetriever, SuiteRow, run_suite, summarize_rows, write_suite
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
    recorder = RecordingRetriever(FakeRetriever())

    def answer_fn(text: str) -> Answer:
        result = recorder.retrieve(text, "hybrid", "headers")
        if text == "question q2":
            return Answer("I don't know.", [], result.chunks, 0.9, "insufficient_context", [])
        return Answer("It is 30 [1].", [1], result.chunks, 0.9, "answered", [])

    questions = [question("q1", "lookup"), question("q2", "unanswerable", answerable=False)]
    rows = run_suite(questions, recorder, answer_fn, ScriptedJudge([2, 2]))

    first, second = rows
    assert (first.hit, first.correctness, first.faithful) == (True, 2, True)
    assert (first.citations_supported, first.citations_total) == (1, 1)
    assert (second.refused, second.hit, second.faithful) == (True, None, None)

    totals = summarize_rows(rows)
    assert totals["hit@5"] == 1.0 and totals["correctness"] == 2.0
    assert totals["correct_refusals"] == "1/1" and totals["false_refusals"] == "0/1"
    assert totals["citation_accuracy"] == 1.0


def test_unsupported_citations_lower_citation_accuracy() -> None:
    recorder = RecordingRetriever(FakeRetriever())

    def answer_fn(text: str) -> Answer:
        result = recorder.retrieve(text, "hybrid", "headers")
        return Answer("It is 30 [1].", [1], result.chunks, 0.9, "answered", [])

    rows = run_suite([question("q1", "lookup")], recorder, answer_fn, ScriptedJudge([1], False))
    assert summarize_rows(rows)["citation_accuracy"] == 0.0


def test_false_refusal_is_counted() -> None:
    rows = [SuiteRow("q1", "lookup", True, True), SuiteRow("q2", "lookup", True, False)]
    assert summarize_rows(rows)["false_refusals"] == "1/2"


def test_write_suite(config_path: Path, tmp_path: Path) -> None:
    rows = [SuiteRow("q1", "lookup", True, False, hit=True, rr=1.0, correctness=2)]
    path = write_suite(tmp_path / "results", rows, load_config(config_path))
    assert path.name.endswith("-suite.json") and '"by_type"' in path.read_text()


def test_agreement_on_a_hand_built_example() -> None:
    assert agreement([(2, 2), (1, 2), (0, 0), (2, 2)]) == 0.75
    assert agreement([]) == 0.0


def test_judge_agreement_uses_the_saved_answers() -> None:
    labels = [
        {"id": "q1", "answer": "a", "score": 2},
        {"id": "q2", "answer": "b", "score": 0},
    ]
    questions = [question("q1", "lookup"), question("q2", "lookup")]
    assert judge_agreement(labels, questions, ScriptedJudge([2, 1])) == (0.5, 2)


def test_pick_covers_types_and_only_uses_test() -> None:
    questions = [question(f"l{i}", "lookup") for i in range(5)]
    questions += [question("k1", "keyword"), question("d1", "keyword", split="dev")]
    assert [q.id for q in pick_for_labelling(questions, 4)] == ["l0", "k1", "l1", "l2"]


def test_collect_labels_saves_resumes_and_skips(tmp_path: Path) -> None:
    path = tmp_path / "labels.yaml"
    questions = [question(f"q{i}", "lookup") for i in range(1, 4)]
    typed = iter(["x", "2", "s", "1"])
    shown: list[str] = []
    added = collect_labels(
        path, questions, lambda q: f"ans {q}", lambda _: next(typed), shown.append
    )
    assert added == 2
    assert any("Type 0, 1, 2" in line for line in shown)

    again = iter(["q"])
    assert collect_labels(path, questions, lambda q: "x", lambda _: next(again), shown.append) == 0
    from rag.eval.labels import load_labels

    assert [(m["id"], m["score"]) for m in load_labels(path)] == [("q1", 2), ("q3", 1)]
    assert load_labels(path)[0]["answer"] == "ans question q1"


@pytest.mark.parametrize("flag", ["--suite golden", "--label", "--judge-agreement"])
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


def test_percentile_is_nearest_rank() -> None:
    from rag.eval.suite import percentile

    values = [float(v) for v in range(1, 21)]
    assert (percentile(values, 50), percentile(values, 95)) == (10.0, 19.0)
    assert percentile([7.0], 95) == 7.0


def test_suite_records_stage_and_llm_timings() -> None:
    from rag.eval.suite import TimedLLM, render_timings, timing_summary

    class TimedRetriever:
        def retrieve(self, *args: object, **kwargs: object) -> RetrievalResult:
            chunks = [chunk("The timeout is 30 seconds.")]
            return RetrievalResult(chunks, 0.9, timings={"embed": 0.1, "rerank": 0.2})

    class RetryingLLM:
        last_attempts = 0

        def complete(self, system: str, user: str) -> str:
            self.last_attempts = 2
            return "It is 30 [1]."

    recorder = RecordingRetriever(TimedRetriever())
    timed = TimedLLM(RetryingLLM())  # type: ignore[arg-type]

    def answer_fn(text: str) -> Answer:
        result = recorder.retrieve(text, "hybrid", "headers")
        reply = timed.complete("rules", text)
        return Answer(reply, [1], result.chunks, 0.9, "answered", [])

    judge = ScriptedJudge([2])
    [row] = run_suite([question("q1", "lookup")], recorder, answer_fn, judge, llm=timed)
    assert set(row.timings) == {"embed", "rerank", "llm"} and row.llm_attempts == 2
    assert timing_summary([row])["embed"]["p50_ms"] == pytest.approx(100.0)
    table = render_timings([row], questions_cached=False)
    assert "LLM calls retried: 1 of 1" in table and "question cache" not in table


def test_an_api_timeout_fails_one_question_not_the_run() -> None:
    import httpx
    import openai

    recorder = RecordingRetriever(FakeRetriever())

    def answer_fn(text: str) -> Answer:
        if text == "question q1":
            raise openai.APITimeoutError(request=httpx.Request("POST", "https://test.invalid"))
        result = recorder.retrieve(text, "hybrid", "headers")
        return Answer("It is 30 [1].", [1], result.chunks, 0.9, "answered", [])

    questions = [question("q1", "lookup"), question("q2", "lookup")]
    rows = run_suite(questions, recorder, answer_fn, ScriptedJudge([2]))
    assert rows[0].refused is None and "timed out" in (rows[0].error or "")
    assert rows[1].correctness == 2
    assert summarize_rows(rows)["failed"] == 1


def test_confidence_gap_compares_composite_with_retrieval_alone() -> None:
    from rag.eval.suite import render_gaps

    def answered(id: str, correctness: int, composite: float, retrieval: float) -> SuiteRow:
        parts = {"composite": composite, "retrieval": retrieval}
        return SuiteRow(id, "lookup", True, False, correctness=correctness, breakdown=parts)

    rows = [
        answered("a", 2, 0.9, 0.8),
        answered("b", 2, 0.7, 0.8),
        answered("c", 1, 0.4, 0.8),
        SuiteRow("refused", "lookup", True, True, correctness=0, breakdown={"retrieval": 0.1}),
    ]
    # Composite: 0.8 - 0.4. Retrieval alone doesn't tell them apart: 0.8 - 0.8.
    assert "(2 and 1): composite 0.400, retrieval alone 0.000" in render_gaps(rows)
    assert render_gaps(rows[:2]) == ""  # nothing incorrect to compare with
