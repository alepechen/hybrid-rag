"""The golden-set suite (Tasks 9-10): retrieval, answer quality, refusals and stage timings."""

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import openai

from rag import tracing
from rag.config import Config
from rag.eval.judge import Judge, JudgeError, check_each_citation
from rag.eval.metrics import K, score_question
from rag.eval.questions import Question
from rag.generate.llm import LLM, LLMError
from rag.models import Answer
from rag.retrieve.pipeline import RetrievalResult

# The stages timed for each question, in pipeline order. `llm` is the answer call alone.
STAGES = ("embed", "dense", "sparse", "fusion", "rerank", "llm")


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
    # The answer's confidence parts and composite; empty for a refusal or a failed question.
    breakdown: dict[str, float] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)  # seconds per stage
    llm_attempts: int | None = None  # requests the answer call sent, if it called the LLM


class RecordingRetriever:
    """Wraps a retriever and keeps its latest result, so retrieval needs no second call."""

    def __init__(self, retriever: Any) -> None:
        self._retriever = retriever
        self.last: RetrievalResult | None = None

    def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
        self.last = self._retriever.retrieve(*args, **kwargs)
        return self.last


class TimedLLM:
    """Wraps an LLM and keeps the duration and request count of its latest call.

    One instance serves one thread: the suite answers its questions one at a time.
    """

    def __init__(self, llm: LLM) -> None:
        self._llm = llm
        self.reset()

    def reset(self) -> None:
        self.seconds: float | None = None
        self.attempts: int | None = None

    def complete(self, system: str, user: str) -> str:
        start = time.perf_counter()
        try:
            return self._llm.complete(system, user)
        finally:
            self.seconds = time.perf_counter() - start
            self.attempts = self._llm.last_attempts


def warm_up(retriever: Any, question: str, strategy: str, mode: str = "hybrid") -> None:
    """Retrieve once, untimed, with reranking on: loads the reranker and builds BM25.

    Otherwise the first question's timings would include the model load, and in a small
    split the slowest question is the p95. A reranker that needs float64 also switches
    here, before anything is scored.
    """
    retriever.retrieve(question, mode, strategy, rerank=True)


def run_suite(
    questions: Sequence[Question],
    recorder: RecordingRetriever,
    answer_fn: Callable[[str], Answer],
    judge: Judge,
    progress: Callable[[str], None] = lambda message: None,
    llm: TimedLLM | None = None,
) -> list[SuiteRow]:
    """Answer and judge every question. A failed LLM or judge call is recorded, not raised.

    That includes API errors such as a timeout that persists after the retry, so one slow
    call doesn't end a long run.

    `answer_fn` must retrieve through `recorder`, so that `recorder.last` is this question's
    retrieval. If it answers through `llm`, the LLM call's time and attempts are recorded.
    """
    rows = []
    for q in questions:
        progress(q.id)
        answerable = bool(q.evidence)
        recorder.last = None  # so a failure can't pick up the previous question's retrieval
        if llm is not None:
            llm.reset()
        with tracing.question_context(q.id):
            try:
                result = answer_fn(q.question)
            except (LLMError, openai.OpenAIError) as error:
                row = SuiteRow(q.id, q.type, answerable, None, error=str(error))
                _record_timings(row, recorder, llm)
                rows.append(row)
                continue
            row = SuiteRow(q.id, q.type, answerable, result.status == "insufficient_context")
            row.breakdown = dict(result.confidence_breakdown)
            _record_timings(row, recorder, llm)
            if answerable and recorder.last is not None:
                score = score_question(q, recorder.last.chunks)
                row.hit, row.rr = score.hit, score.rr
            try:
                _judge_row(row, q, result, judge)
            except (LLMError, JudgeError, openai.OpenAIError) as error:
                row.error = str(error)
        rows.append(row)
    return rows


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
        row.timings = dict(result.timings)
        if answerable:
            score = score_question(q, result.chunks)
            row.hit, row.rr = score.hit, score.rr
        rows.append(row)
    return rows


def _record_timings(row: SuiteRow, recorder: RecordingRetriever, llm: TimedLLM | None) -> None:
    if recorder.last is not None:
        row.timings = dict(recorder.last.timings)
    if llm is not None and llm.seconds is not None:
        row.timings["llm"] = llm.seconds
        row.llm_attempts = llm.attempts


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

    Retrieval-only rows count for hit@5 and MRR@5; the refusal counts use answered rows only.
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
        f"hit@{K}": _mean([r.hit for r in done if r.hit is not None]),
        f"mrr@{K}": _mean([r.rr for r in done if r.rr is not None]),
        "correctness": _mean([r.correctness for r in done if r.correctness is not None]),
        "faithfulness": _mean([r.faithful for r in done if r.faithful is not None]),
        "citation_accuracy": sum(r.citations_supported for r in done) / total if total else None,
        "correct_refusals": correct if answered else None,
        "false_refusals": false if answered else None,
    }


def render_suite(rows: Sequence[SuiteRow], config: Config, split: str | None = None) -> str:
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
        f"split {split or 'all'}" + (" / retrieval only" if retrieval_only else ""),
        "" if retrieval_only else "Correctness is the mean of the judge's 0-2 score.",
        "",
        "| type | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for name, summary in summaries.items():
        out.append(f"| {name} | " + " | ".join(cell(summary[c]) for c in columns) + " |")
    if failed := [r.id for r in rows if (r.refused is None and not r.retrieval_only) or r.error]:
        out += ["", f"Failed or only partly judged (left out of some averages): {failed}"]
    return "\n".join(out) + "\n"


def render_gaps(rows: Sequence[SuiteRow]) -> str:
    """Mean confidence of correct answers minus incorrect ones: the composite and retrieval alone.

    Correct means the judge scored 2. Only answered, judged rows count. Empty text if there
    are no correct or no incorrect answers to compare.
    """
    answers = [r for r in rows if r.refused is False and r.correctness is not None]
    answers = [r for r in answers if "composite" in r.breakdown and "retrieval" in r.breakdown]
    right = [r for r in answers if r.correctness == 2]
    wrong = [r for r in answers if r.correctness != 2]
    if not right or not wrong:
        return ""

    def gap(part: str) -> float:
        return sum(r.breakdown[part] for r in right) / len(right) - sum(
            r.breakdown[part] for r in wrong
        ) / len(wrong)

    return (
        f"Confidence gap, correct minus incorrect answers ({len(right)} and {len(wrong)}): "
        f"composite {gap('composite'):.3f}, retrieval alone {gap('retrieval'):.3f}\n"
    )


def percentile(values: Sequence[float], p: float) -> float:
    """The nearest-rank percentile: the smallest value with at least `p`% of values at or below."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    return ordered[max(math.ceil(p / 100 * len(ordered)) - 1, 0)]


def timing_summary(rows: Sequence[SuiteRow]) -> dict[str, dict[str, float]]:
    """p50 and p95 in milliseconds, and the count, for each stage that has timings."""
    summary = {}
    for stage in STAGES:
        values = [r.timings[stage] * 1000 for r in rows if stage in r.timings]
        if values:
            summary[stage] = {
                "n": len(values),
                "p50_ms": percentile(values, 50),
                "p95_ms": percentile(values, 95),
            }
    return summary


def render_timings(rows: Sequence[SuiteRow], questions_cached: bool) -> str:
    """The stage timings table, with notes on what the numbers include."""
    out = ["| stage | n | p50 ms | p95 ms |", "|---|---|---|---|"]
    for stage, s in timing_summary(rows).items():
        out.append(f"| {stage} | {s['n']:.0f} | {s['p50_ms']:.1f} | {s['p95_ms']:.1f} |")
    if questions_cached:
        out.append("\n`embed` reads the question cache, so it is not API latency.")
    called = [r for r in rows if r.llm_attempts is not None]
    if called:
        retried = sum(r.llm_attempts > 1 for r in called if r.llm_attempts is not None)
        out.append(f"\nLLM calls retried: {retried} of {len(called)} (`llm` includes the retry).")
    return "\n".join(out) + "\n"


def write_suite(
    directory: Path,
    rows: Sequence[SuiteRow],
    config: Config,
    now: datetime | None = None,
    split: str | None = None,
) -> Path:
    """Write `<timestamp>-suite.json` with the settings, totals, timings and per-question rows."""
    now = now or datetime.now()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{now.strftime('%Y%m%d-%H%M%S')}-suite.json"
    raw = {
        "timestamp": now.isoformat(timespec="seconds"),
        "config": config.to_dict(),
        "split": split or "all",
        "retrieval_only": bool(rows) and all(r.retrieval_only for r in rows),
        "summary": summarize_rows(rows),
        "timings": timing_summary(rows),
        "by_type": {
            kind: summarize_rows([r for r in rows if r.type == kind])
            for kind in sorted({r.type for r in rows})
        },
        "questions": [asdict(r) for r in rows],
    }
    path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return path
