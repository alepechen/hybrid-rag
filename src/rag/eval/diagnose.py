"""`rag eval --diagnose` (Task 10): where in the pipeline each dev question's evidence was lost.

For each evidence item, it shows the rank of the first matching chunk in the dense list,
the BM25 list, the fused list, the reranker's order and the final list, and a verdict.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from rag.config import RetrievalConfig
from rag.eval.metrics import is_relevant
from rag.eval.questions import Evidence, Question
from rag.models import ScoredChunk
from rag.retrieve.pipeline import RetrievalResult, cap_per_section

FOUND = "found"
NEITHER = "found by neither"
FUSION = "lost in fusion"
RERANKING = "lost in reranking"
SECTION_CAP = "lost to section cap"


@dataclass(frozen=True)
class Diagnosis:
    """One evidence item's ranks (from 1; `None` = absent) and verdict."""

    question_id: str
    type: str
    source: str
    dense: int | None
    sparse: int | None
    fused: int | None
    reranked: int | None
    final: int | None
    verdict: str


def _first_rank(chunks: Sequence[ScoredChunk] | None, item: Evidence) -> int | None:
    if chunks is None:
        return None
    return next((i for i, c in enumerate(chunks, start=1) if is_relevant(c, item)), None)


def _best_rank(chunks: Sequence[ScoredChunk], item: Evidence, search: str) -> int | None:
    ranks = [int(c.ranks[search]) for c in chunks if search in c.ranks and is_relevant(c, item)]
    return min(ranks, default=None)


def diagnose_result(
    question: Question, result: RetrievalResult, settings: RetrievalConfig, rerank: bool
) -> list[Diagnosis]:
    """Diagnose one hybrid retrieval of `question`, one row per evidence item.

    Verdicts: `found` (in the final list); `found by neither` (in neither search's top k);
    `lost in fusion` (found by a search but ranked below the reranker's pool, or below
    `final_k` without reranking); `lost to section cap` (every matching chunk was removed
    by the cap); otherwise `lost in reranking`.
    """
    rows = []
    for item in question.evidence:
        fused = _first_rank(result.candidates, item)
        final = _first_rank(result.chunks, item)
        if final is not None:
            verdict = FOUND
        elif fused is None:
            verdict = NEITHER
        elif rerank and fused > settings.rerank_candidates:
            verdict = FUSION
        elif settings.max_per_section and _cut_by_cap(result, item, settings, rerank):
            verdict = SECTION_CAP
        else:
            verdict = RERANKING if rerank else FUSION
        rows.append(
            Diagnosis(
                question_id=question.id,
                type=question.type,
                source=item.source,
                dense=_best_rank(result.candidates, item, "dense"),
                sparse=_best_rank(result.candidates, item, "sparse"),
                fused=fused,
                reranked=_first_rank(result.reranked, item),
                final=final,
                verdict=verdict,
            )
        )
    return rows


def _cut_by_cap(
    result: RetrievalResult, item: Evidence, settings: RetrievalConfig, rerank: bool
) -> bool:
    """True if a matching chunk was in the ordered list but none survived the cap."""
    ordered = (result.reranked if rerank else result.candidates) or []
    capped = cap_per_section(ordered, settings.max_per_section)
    return _first_rank(ordered, item) is not None and _first_rank(capped, item) is None


def run_diagnose(
    questions: Sequence[Question],
    retriever: Any,
    strategy: str,
    settings: RetrievalConfig,
    progress: Callable[[str], None] = lambda message: None,
) -> list[Diagnosis]:
    """Retrieve each answerable dev question in hybrid mode and diagnose it. No LLM calls."""
    if not_dev := [q.id for q in questions if q.split != "dev"]:
        raise ValueError(f"--diagnose uses only the dev split; not dev: {not_dev}")
    rows = []
    for q in questions:
        if not q.evidence:
            continue
        progress(q.id)
        result = retriever.retrieve(q.question, "hybrid", strategy, settings=settings)
        rows += diagnose_result(q, result, settings, settings.use_reranker)
    return rows


def render_diagnose(rows: Sequence[Diagnosis], settings: RetrievalConfig) -> str:
    """A Markdown table, failures first, then a count per verdict."""

    def cell(value: int | None) -> str:
        return "-" if value is None else str(value)

    out = [
        f"Hybrid, k_dense {settings.k_dense}, k_sparse {settings.k_sparse}, rerank "
        f"{'on' if settings.use_reranker else 'off'} (pool {settings.rerank_candidates}), "
        f"final_k {settings.final_k}, max_per_section {settings.max_per_section}",
        "",
        "| question | type | source | dense | sparse | fused | reranked | final | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: r.verdict == FOUND):
        out.append(
            f"| {r.question_id} | {r.type} | {r.source} | {cell(r.dense)} | {cell(r.sparse)} "
            f"| {cell(r.fused)} | {cell(r.reranked)} | {cell(r.final)} | {r.verdict} |"
        )
    verdicts = [FOUND, NEITHER, FUSION, RERANKING, SECTION_CAP]
    counts = ", ".join(f"{v}: {sum(r.verdict == v for r in rows)}" for v in verdicts)
    return "\n".join([*out, "", counts]) + "\n"
