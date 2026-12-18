"""The golden-set suite (Task 9): retrieval, answer quality and refusals, per question type."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rag import tracing
from rag.config import Config
from rag.eval.judge import Judge, JudgeError, check_each_citation
from rag.eval.metrics import K, score_question
from rag.eval.questions import Question
from rag.generate.llm import LLMError
from rag.models import Answer
from rag.retrieve.pipeline import RetrievalResult


@dataclass
class SuiteRow:
    """One question's results. `None` means the metric does not apply or the call failed."""

    id: str
    type: str
    answerable: bool
    refused: bool | None  # None if answering failed
    hit: bool | None = None  # answerable questions only
    rr: float | None = None
    correctness: int | None = None  # 0, 1 or 2, from the judge
    faithful: bool | None = None  # answered questions only
    citations_supported: int = 0
    citations_total: int = 0
    error: str | None = None


class RecordingRetriever:
    """Wraps a retriever and keeps its latest result, so retrieval needs no second call."""

    def __init__(self, retriever: Any) -> None:
        self._retriever = retriever
        self.last: RetrievalResult | None = None

    def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
        self.last = self._retriever.retrieve(*args, **kwargs)
        return self.last


def run_suite(
    questions: Sequence[Question],
    recorder: RecordingRetriever,
    answer_fn: Callable[[str], Answer],
    judge: Judge,
    progress: Callable[[str], None] = lambda message: None,
) -> list[SuiteRow]:
    """Answer and judge every question. A failed LLM or judge call is recorded, not raised.

    `answer_fn` must retrieve through `recorder`, so that `recorder.last` is this question's
    retrieval.
    """
    rows = []
    for q in questions:
        progress(q.id)
        answerable = bool(q.evidence)
        with tracing.question_context(q.id):
            try:
                result = answer_fn(q.question)
            except LLMError as error:
                rows.append(SuiteRow(q.id, q.type, answerable, None, error=str(error)))
                continue
            row = SuiteRow(q.id, q.type, answerable, result.status == "insufficient_context")
            if answerable and recorder.last is not None:
                score = score_question(q, recorder.last.chunks)
                row.hit, row.rr = score.hit, score.rr
            try:
                _judge_row(row, q, result, judge)
            except (LLMError, JudgeError) as error:
                row.error = str(error)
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
    """The suite's numbers for `rows`. A metric with nothing to average is `None`."""
    done = [r for r in rows if r.refused is not None]
    unanswerable = [r for r in done if not r.answerable]
    others = [r for r in done if r.answerable]
    total = sum(r.citations_total for r in done)
    return {
        "questions": len(rows),
        "failed": len(rows) - len(done),
        f"hit@{K}": _mean([r.hit for r in done if r.hit is not None]),
        f"mrr@{K}": _mean([r.rr for r in done if r.rr is not None]),
        "correctness": _mean([r.correctness for r in done if r.correctness is not None]),
        "faithfulness": _mean([r.faithful for r in done if r.faithful is not None]),
        "citation_accuracy": sum(r.citations_supported for r in done) / total if total else None,
        "correct_refusals": f"{sum(bool(r.refused) for r in unanswerable)}/{len(unanswerable)}",
        "false_refusals": f"{sum(bool(r.refused) for r in others)}/{len(others)}",
    }


def render_suite(rows: Sequence[SuiteRow], config: Config) -> str:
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
    out = [
        f"Settings: {config.chunking.strategy} / {config.retrieval.mode} / "
        f"rerank {'on' if config.retrieval.use_reranker else 'off'}",
        "Correctness is the mean of the judge's 0-2 score.",
        "",
        "| type | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for name, summary in summaries.items():
        out.append(f"| {name} | " + " | ".join(cell(summary[c]) for c in columns) + " |")
    if failed := [r.id for r in rows if r.refused is None or r.error]:
        out += ["", f"Failed or only partly judged (left out of some averages): {failed}"]
    return "\n".join(out) + "\n"


def write_suite(
    directory: Path, rows: Sequence[SuiteRow], config: Config, now: datetime | None = None
) -> Path:
    """Write `<timestamp>-suite.json` with the settings, totals and per-question rows."""
    now = now or datetime.now()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{now.strftime('%Y%m%d-%H%M%S')}-suite.json"
    raw = {
        "timestamp": now.isoformat(timespec="seconds"),
        "config": config.to_dict(),
        "summary": summarize_rows(rows),
        "by_type": {
            kind: summarize_rows([r for r in rows if r.type == kind])
            for kind in sorted({r.type for r in rows})
        },
        "questions": [asdict(r) for r in rows],
    }
    path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return path
