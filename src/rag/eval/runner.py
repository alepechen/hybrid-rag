"""Run the evaluation: the retrieval matrix and the end-to-end pass."""

import itertools
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

from rag import tracing
from rag.config import MODES, STRATEGIES, Config
from rag.eval.metrics import K, QuestionScore, Summary, score_question, summarize, summarize_by_type
from rag.eval.questions import Question
from rag.models import Answer
from rag.retrieve.pipeline import RetrievalResult

CITATION = re.compile(r"\[\d+\]")


class RetrieverLike(Protocol):
    def retrieve(
        self, question: str, mode: str, strategy: str, rerank: bool | None = None
    ) -> RetrievalResult: ...


@dataclass(frozen=True)
class RunResult:
    strategy: str
    mode: str
    rerank: bool
    scores: list[QuestionScore]

    @property
    def overall(self) -> Summary:
        return summarize(self.scores)


def run_matrix(
    retriever: RetrieverLike,
    questions: Sequence[Question],
    progress: Callable[[str], None] = lambda message: None,
) -> list[RunResult]:
    """Every strategy x mode x reranker setting (18), scored on the answerable questions."""
    answerable = [q for q in questions if q.evidence]
    runs = []
    for strategy, mode, rerank in itertools.product(STRATEGIES, MODES, (True, False)):
        progress(f"{strategy} / {mode} / rerank {'on' if rerank else 'off'}")
        scores = []
        for q in answerable:
            with tracing.question_context(q.id):
                chunks = retriever.retrieve(q.question, mode, strategy, rerank).chunks
            scores.append(score_question(q, chunks))
        runs.append(RunResult(strategy, mode, rerank, scores))
    return runs


@dataclass(frozen=True)
class EndToEndRow:
    id: str
    type: str
    answerable: bool
    status: str | None  # None if the LLM call failed
    confidence: float | None  # retrieval confidence; None with the reranker off
    cited: bool
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    composite: float | None = None


def run_end_to_end(
    config: Config,
    questions: Sequence[Question],
    answer_fn: Callable[[str], Answer],
    progress: Callable[[str], None] = lambda message: None,
) -> list[EndToEndRow]:
    """Answer every question with the default config. A failed LLM call is recorded, not raised.

    `answer_fn` maps a question to an `Answer`; the caller binds the retriever and the LLM.
    """
    from rag.generate.llm import LLMError

    rows = []
    for q in questions:
        progress(q.id)
        try:
            with tracing.question_context(q.id), tracing.request("ask", input=q.question):
                result = answer_fn(q.question)
        except LLMError as error:
            rows.append(EndToEndRow(q.id, q.type, bool(q.evidence), None, 0.0, False, str(error)))
            continue
        rows.append(
            EndToEndRow(
                id=q.id,
                type=q.type,
                answerable=bool(q.evidence),
                status=result.status,
                # The gate uses retrieval confidence, so that is what the threshold is tuned on.
                confidence=result.confidence_breakdown.get("retrieval"),
                cited=bool(CITATION.search(result.text)),
                warnings=list(result.warnings),
                composite=result.confidence_breakdown.get("composite"),
            )
        )
    return rows


def suggest_threshold(answerable: Sequence[float], unanswerable: Sequence[float]) -> float | None:
    """A `min_confidence` that sorts the two groups best, or None if either group is empty.

    The gate refuses when confidence < threshold. Candidates are the midpoints between
    neighbouring values. The best one gets the most questions right; ties go to the lowest,
    because a false refusal costs more than an unneeded LLM call.
    """
    if not answerable or not unanswerable:
        return None
    values = sorted({*answerable, *unanswerable})
    if len(values) == 1:
        return values[0]
    candidates = [(a + b) / 2 for a, b in itertools.pairwise(values)]

    def correct(t: float) -> int:
        return sum(c >= t for c in answerable) + sum(c < t for c in unanswerable)

    return max(candidates, key=lambda t: (correct(t), -t))


def end_to_end_summary(rows: Sequence[EndToEndRow]) -> dict:
    done = [r for r in rows if r.status is not None]
    answerable = [r for r in done if r.answerable]
    unanswerable = [r for r in done if not r.answerable]
    answered = [r for r in answerable if r.status == "answered"]
    return {
        "unanswerable_refused": sum(r.status == "insufficient_context" for r in unanswerable),
        "unanswerable_total": len(unanswerable),
        "false_refusals": sum(r.status == "insufficient_context" for r in answerable),
        "answerable_total": len(answerable),
        "answered_without_citation": sum(not r.cited for r in answered),
        "citation_warnings": sum(bool(r.warnings) for r in done),
        "failed": [r.id for r in rows if r.status is None],
        # With the reranker off there is no confidence, so nothing to suggest.
        "suggested_min_confidence": suggest_threshold(
            [r.confidence for r in answerable if r.confidence is not None],
            [r.confidence for r in unanswerable if r.confidence is not None],
        ),
    }


def _pct(value: float) -> str:
    return f"{value:.2f}"


def render_markdown(
    runs: Sequence[RunResult],
    rows: Sequence[EndToEndRow] | None,
    config: Config,
    timestamp: str,
) -> str:
    types = sorted({s.type for run in runs for s in run.scores})
    out = [f"# Evaluation results ({timestamp})", ""]
    out += [f"## Retrieval (hit@{K}, MRR@{K})", ""]
    out += ["| strategy | mode | reranker | hit@5 | MRR@5 |", "|---|---|---|---|---|"]
    for run in runs:
        s = run.overall
        out.append(
            f"| {run.strategy} | {run.mode} | {'on' if run.rerank else 'off'} "
            f"| {_pct(s.hit)} | {_pct(s.mrr)} |"
        )
    n = runs[0].overall.count if runs else 0
    out += ["", f"{n} answerable questions: one question is worth about {100 / max(n, 1):.0f}"]
    out[-1] += " points of hit@5. Small differences are noise."

    out += ["", "## By question type (hit@5 / MRR@5)", ""]
    out += ["| strategy | mode | reranker | " + " | ".join(types) + " |"]
    out += ["|---|---|---|" + "---|" * len(types)]
    for run in runs:
        by_type = summarize_by_type(run.scores)
        cells = [
            f"{_pct(by_type[t].hit)} / {_pct(by_type[t].mrr)} (n={by_type[t].count})"
            if t in by_type
            else "-"
            for t in types
        ]
        out.append(
            f"| {run.strategy} | {run.mode} | {'on' if run.rerank else 'off'} | "
            + " | ".join(cells)
            + " |"
        )

    if rows is not None:
        d = end_to_end_summary(rows)
        current = config.reranker.min_confidence
        out += ["", "## End to end (default config)", ""]
        out += [
            f"Settings: {config.chunking.strategy} / {config.retrieval.mode} / "
            f"rerank {'on' if config.retrieval.use_reranker else 'off'}, "
            f"min_confidence {current}",
            "",
            f"- unanswerable correctly refused: {d['unanswerable_refused']} of "
            f"{d['unanswerable_total']}",
            f"- answerable wrongly refused: {d['false_refusals']} of {d['answerable_total']}",
            f"- answered with no [n] citation: {d['answered_without_citation']}",
            f"- answers with citation warnings: {d['citation_warnings']}",
        ]
        if d["failed"]:
            out.append(f"- LLM call failed (excluded from the counts above): {d['failed']}")
        suggested = d["suggested_min_confidence"]
        out += [
            f"- suggested min_confidence: {'n/a' if suggested is None else f'{suggested:.2f}'} "
            f"(current {current}; update config.yaml by hand)",
            "",
            "| id | type | status | confidence | composite | cited | citation warnings |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in sorted(rows, key=lambda r: (r.answerable, r.confidence or 0.0)):
            confidence = "n/a" if r.confidence is None else f"{r.confidence:.2f}"
            out.append(
                f"| {r.id} | {r.type} | {r.status or 'error'} | {confidence} "
                f"| {'-' if r.composite is None else f'{r.composite:.2f}'} "
                f"| {'yes' if r.cited else 'no'} | {'; '.join(r.warnings) or '-'} |"
            )
    return "\n".join(out) + "\n"


def write_results(
    directory: Path,
    runs: Sequence[RunResult],
    rows: Sequence[EndToEndRow] | None,
    config: Config,
    now: datetime | None = None,
) -> tuple[Path, str]:
    """Write `<timestamp>.md` and `<timestamp>.json`. Returns the Markdown path and text."""
    now = now or datetime.now()
    stamp = now.strftime("%Y%m%d-%H%M%S")
    directory.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(runs, rows, config, now.strftime("%Y-%m-%d %H:%M"))
    raw = {
        "timestamp": now.isoformat(timespec="seconds"),
        "config": config.to_dict(),
        "retrieval": [
            {
                "strategy": r.strategy,
                "mode": r.mode,
                "rerank": r.rerank,
                "hit": r.overall.hit,
                "mrr": r.overall.mrr,
                "questions": [asdict(s) for s in r.scores],
            }
            for r in runs
        ],
        "end_to_end": None
        if rows is None
        else {"summary": end_to_end_summary(rows), "questions": [asdict(r) for r in rows]},
    }
    (directory / f"{stamp}.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    path = directory / f"{stamp}.md"
    path.write_text(markdown, encoding="utf-8")
    return path, markdown
