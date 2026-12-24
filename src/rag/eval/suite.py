"""The golden-set suite (Task 9): retrieval, answer quality and refusals."""

import itertools
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import openai

from rag import tracing
from rag.config import Config
from rag.eval.judge import Judge, JudgeError, check_each_citation
from rag.eval.metrics import K, score_question
from rag.eval.questions import QUESTION_TYPES, Question
from rag.generate.llm import LLMError, is_retryable
from rag.models import Answer
from rag.retrieve.pipeline import RetrievalResult

# Questions that fail one after another point at a broken key, model or quota, not bad luck.
MAX_CONSECUTIVE_FAILURES = 5


@dataclass
class SuiteRow:
    """One question's results. `None` means the metric does not apply or the call failed.

    A `retrieval_only` row has no answer, so `refused` is `None` there without meaning
    the question failed.
    """

    id: str
    type: str
    answerable: bool
    refused: bool | None  # None if answering failed, or in a retrieval-only row
    hit: bool | None = None  # answerable questions only
    rr: float | None = None
    correctness: int | None = None  # 0, 1 or 2, from the judge
    faithful: bool | None = None  # answered questions only
    citations_supported: int = 0
    citations_total: int = 0
    error: str | None = None
    retrieval_only: bool = False
    # The generated text, kept in the results file so a person can read what was judged.
    answer: str | None = None


class RecordingRetriever:
    """Wraps a retriever and keeps its latest result, so retrieval needs no second call.

    The suite makes a new one for each question, so no state is shared between questions.
    """

    def __init__(self, retriever: Any) -> None:
        self._retriever = retriever
        self.last: RetrievalResult | None = None

    def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
        self.last = self._retriever.retrieve(*args, **kwargs)
        return self.last


class SuiteAborted(Exception):
    """Too many questions in a row failed: something is wrong that more questions won't fix."""


def _per_question(error: Exception) -> bool:
    """Whether a failed call is one question's problem rather than the whole run's.

    A cut-off, filtered or empty reply and a judge reply that stays unusable belong to one
    question. So does a temporary API error that is still there after the retry. A bad API
    key, an unknown model or a malformed request would fail every question, so those stop
    the run.
    """
    if isinstance(error, LLMError | JudgeError):
        return True
    return isinstance(error, openai.OpenAIError) and is_retryable(error)


def run_suite(
    questions: Sequence[Question],
    retriever: Any,
    answer_fn: Callable[[str, Any], Answer],
    judge: Judge,
    progress: Callable[[str], None] = lambda message: None,
    rows: list[SuiteRow] | None = None,
) -> list[SuiteRow]:
    """Answer and judge every question. A failure that belongs to one question is recorded.

    Each row is appended to `rows` as soon as it is done, so a caller that passes its own
    list still has the finished rows if the run stops with an error.

    Errors that would fail every question (see `_per_question`) are raised, and so is
    `SuiteAborted` after `MAX_CONSECUTIVE_FAILURES` failed questions in a row.

    `answer_fn(question, retriever)` must retrieve through the retriever it is given: that is
    a recording wrapper of `retriever`, made for this question alone, and its retrieval is
    what gets scored.
    """
    rows = [] if rows is None else rows
    in_a_row = 0
    for q in questions:
        progress(q.id)
        with tracing.question_context(q.id), tracing.request("ask", input=q.question):
            row = _run_question(q, RecordingRetriever(retriever), answer_fn, judge)
        rows.append(row)
        in_a_row = in_a_row + 1 if row.error else 0
        if in_a_row >= MAX_CONSECUTIVE_FAILURES:
            raise SuiteAborted(
                f"{in_a_row} questions in a row failed, so the run was stopped. "
                f"The last error: {row.error}"
            )
    return rows


def _run_question(
    q: Question,
    recorder: RecordingRetriever,
    answer_fn: Callable[[str, Any], Answer],
    judge: Judge,
) -> SuiteRow:
    answerable = bool(q.evidence)
    try:
        result = answer_fn(q.question, recorder)
    except (LLMError, openai.OpenAIError) as error:
        if not _per_question(error):
            raise
        row = SuiteRow(q.id, q.type, answerable, None, error=str(error))
        _score_retrieval(row, q, recorder)  # retrieval ran before the LLM call failed
        if isinstance(error, LLMError):
            # A cut-off, filtered or empty reply is a bad answer, so it counts as wrong rather
            # than dropping out of the average. A timeout says nothing about the answer.
            row.correctness = 0
        return row
    row = SuiteRow(q.id, q.type, answerable, result.status == "insufficient_context")
    row.answer = result.text
    _score_retrieval(row, q, recorder)
    try:
        _judge_row(row, q, result, judge)
    except (LLMError, JudgeError, openai.OpenAIError) as error:
        if not _per_question(error):
            raise
        row.error = str(error)
    return row


def _score_retrieval(row: SuiteRow, q: Question, recorder: RecordingRetriever) -> None:
    if q.evidence and recorder.last is not None:
        score = score_question(q, recorder.last.chunks)
        row.hit, row.rr = score.hit, score.rr


def run_retrieval_suite(
    questions: Sequence[Question],
    retriever: Any,
    mode: str,
    strategy: str,
    progress: Callable[[str], None] = lambda message: None,
) -> list[SuiteRow]:
    """Retrieve for every question and score it; no LLM and no judge."""
    rows = []
    for q in questions:
        progress(q.id)
        answerable = bool(q.evidence)
        with tracing.question_context(q.id):
            result = retriever.retrieve(q.question, mode, strategy)
        row = SuiteRow(q.id, q.type, answerable, None, retrieval_only=True)
        if answerable:
            score = score_question(q, result.chunks)
            row.hit, row.rr = score.hit, score.rr
        rows.append(row)
    return rows


def _judge_row(row: SuiteRow, q: Question, result: Answer, judge: Judge) -> None:
    """Fill in the judge's scores. Only answered questions have claims and citations to check."""
    row.correctness = judge.correctness(q.question, q.reference_answer or "", result.text)
    if result.status == "answered":
        row.faithful = judge.faithful(result.text, [s.chunk.text for s in result.sources])
        checked = check_each_citation(result, judge)
        row.citations_total = len(checked)
        row.citations_supported = sum(supported for _, _, supported in checked)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_rows(rows: Sequence[SuiteRow]) -> dict[str, Any]:
    """The suite's numbers for `rows`. A metric with nothing to average is `None`.

    Retrieval and correctness cover every row that has the score, including a question whose
    answer failed: retrieval still ran, and a cut-off or filtered reply counts as correctness 0
    (see `_run_question`). The refusal counts and citations use answered rows only.
    """
    done = [r for r in rows if r.retrieval_only or r.refused is not None]
    answered = [r for r in done if not r.retrieval_only]
    unanswerable = [r for r in answered if not r.answerable]
    others = [r for r in answered if r.answerable]
    total = sum(r.citations_total for r in done)
    correct = f"{sum(bool(r.refused) for r in unanswerable)}/{len(unanswerable)}"
    false = f"{sum(bool(r.refused) for r in others)}/{len(others)}"
    return {
        "questions": len(rows),
        "failed": len(rows) - len(done),
        f"hit@{K}": _mean([r.hit for r in rows if r.hit is not None]),
        f"mrr@{K}": _mean([r.rr for r in rows if r.rr is not None]),
        "correctness": _mean([r.correctness for r in rows if r.correctness is not None]),
        "faithfulness": _mean([r.faithful for r in done if r.faithful is not None]),
        "citation_accuracy": sum(r.citations_supported for r in done) / total if total else None,
        "correct_refusals": correct if answered else None,
        "false_refusals": false if answered else None,
    }


def render_suite(rows: Sequence[SuiteRow], config: Config, sample: str | None = None) -> str:
    """The overall numbers, then one row per question type."""

    def cell(value: Any) -> str:
        if value is None:
            return "-"
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    groups = {"all": rows}
    for kind in sorted({r.type for r in rows}):
        groups[kind] = [r for r in rows if r.type == kind]
    summaries = {name: summarize_rows(group) for name, group in groups.items()}
    columns = [c for c in next(iter(summaries.values())) if c != "failed"]
    retrieval_only = bool(rows) and all(r.retrieval_only for r in rows)
    if retrieval_only:
        columns = ["questions", f"hit@{K}", f"mrr@{K}"]
    out = [
        f"Settings: {config.chunking.strategy} / {config.retrieval.mode} / "
        f"rerank {'on' if config.retrieval.use_reranker else 'off'} / "
        f"{sample or 'all questions'}" + (" / retrieval only" if retrieval_only else ""),
        "" if retrieval_only else "Correctness is the mean of the judge's 0-2 score.",
        "",
        "| type | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for name, summary in summaries.items():
        out.append(f"| {name} | " + " | ".join(cell(summary[c]) for c in columns) + " |")
    if failed := [r.id for r in rows if r.error]:
        out += [
            "",
            f"{len(failed)} of {len(rows)} questions had an error: {failed}. Their retrieval "
            "scores count, but a question with no answer or no judge score is left out of the "
            "other averages. A cut-off or filtered reply counts as correctness 0.",
        ]
    return "\n".join(out) + "\n"


def write_suite(
    directory: Path,
    rows: Sequence[SuiteRow],
    config: Config,
    now: datetime | None = None,
    sample: str | None = None,
) -> Path:
    """Write `<timestamp>-<strategy>-<mode>-suite.json`: the settings, totals and every row.

    The file is created exclusively, so a second run that starts in the same second gets
    `-2` after the timestamp instead of overwriting the first.
    """
    now = now or datetime.now()
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{now.strftime('%Y%m%d-%H%M%S')}-{config.chunking.strategy}-{config.retrieval.mode}"
    raw = {
        "timestamp": now.isoformat(timespec="seconds"),
        "config": config.to_dict(),
        "questions_run": sample or "all",
        "retrieval_only": bool(rows) and all(r.retrieval_only for r in rows),
        "summary": summarize_rows(rows),
        "by_type": {
            kind: summarize_rows([r for r in rows if r.type == kind])
            for kind in sorted({r.type for r in rows})
        },
        "questions": [asdict(r) for r in rows],
    }
    text = json.dumps(raw, indent=2)
    for attempt in itertools.count(1):
        path = directory / (
            f"{stem}-suite.json" if attempt == 1 else f"{stem}-{attempt}-suite.json"
        )
        try:
            with path.open("x", encoding="utf-8") as file:
                file.write(text)
        except FileExistsError:
            continue
        return path
    raise AssertionError("unreachable")


def pick_balanced(questions: Sequence[Question], count: int) -> list[Question]:
    """`count` questions, taking one type at a time so every type is covered.

    Within a type, questions keep their file order, so the same call picks the same ones.
    """
    queues = [[q for q in questions if q.type == t] for t in QUESTION_TYPES]
    picked: list[Question] = []
    while len(picked) < count and any(queues):
        for queue in queues:
            if queue and len(picked) < count:
                picked.append(queue.pop(0))
    return picked
