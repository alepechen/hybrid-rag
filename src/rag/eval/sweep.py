"""`rag eval --sweep` (Task 10): try retrieval settings on the dev split, retrieval only.

The grid lives here, not in `config.yaml`: it describes an experiment, not a setting, and
keeping it out of the config keeps `config_hash` the same for equal runtime settings.

With reranking on, the fusion weights only matter when the reranker sees fewer
candidates than the two searches return together: it re-scores every candidate it is
given and ignores the fused order. Combinations that can't differ are merged into one row.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from rag.config import MODES, RetrievalConfig
from rag.eval.metrics import K, score_question
from rag.eval.questions import Question

K_CANDIDATES = (5, 10, 20)  # used for both k_dense and k_sparse
RERANK_CANDIDATES = (10, 20)
WEIGHTS_DENSE = (0.3, 0.5, 0.7)  # weight_sparse = 1 - weight_dense
MAX_PER_SECTION = (0, 2)
MRR_DIGITS = 6  # MRR values equal to this many digits count as a tie


@dataclass(frozen=True)
class SweepSetting:
    """One row's settings. `kind` is `current`, `grid` or `reference` (never adopted)."""

    kind: str
    mode: str
    rerank: bool
    settings: RetrievalConfig

    @property
    def weights_matter(self) -> bool:
        return weights_matter(self.mode, self.rerank, self.settings)


@dataclass(frozen=True)
class SweepResult:
    setting: SweepSetting
    hits: int
    total: int
    mrr: float
    changes: int  # settings that differ from the current config

    @property
    def score(self) -> tuple[int, float]:
        return (self.hits, round(self.mrr, MRR_DIGITS))


@dataclass(frozen=True)
class SweepReport:
    """`candidates` is best first; `recommended` is `None` when the current settings stay."""

    candidates: list[SweepResult]
    references: list[SweepResult]
    current: SweepResult
    recommended: SweepResult | None
    ties_with_best: int


def weights_matter(mode: str, rerank: bool, settings: RetrievalConfig) -> bool:
    """Whether the fusion weights can change the result.

    They can without reranking, and with it only if the reranker sees fewer candidates
    than the two searches can return together, so the weights decide which are cut.
    """
    if mode != "hybrid":
        return False
    return not rerank or settings.rerank_candidates < settings.k_dense + settings.k_sparse


def _effective_key(setting: SweepSetting) -> tuple[Any, ...]:
    """Equal keys give equal results, so only one of those settings needs a row."""
    s = setting.settings
    k_dense = s.k_dense if setting.mode != "sparse" else None
    k_sparse = s.k_sparse if setting.mode != "dense" else None
    available = (k_dense or 0) + (k_sparse or 0)
    pool = min(s.rerank_candidates, available) if setting.rerank else None
    weights = None
    if setting.weights_matter:
        weights = (round(s.weight_dense / (s.weight_dense + s.weight_sparse), 6), s.rrf_k)
    return (setting.mode, setting.rerank, k_dense, k_sparse, pool, weights, s.max_per_section)


def build_grid(current: RetrievalConfig) -> tuple[list[SweepSetting], list[SweepSetting]]:
    """The rows that may be adopted (the current settings first), and the reference rows.

    Grid rows are hybrid with reranking on: without the reranker there is no retrieval
    confidence, and the confidence gate needs one. Reference rows try each mode with the
    reranker on and off, using the current settings otherwise.
    """
    current_row = SweepSetting("current", current.mode, current.use_reranker, current)
    rows, seen = [current_row], {_effective_key(current_row)}
    for k in K_CANDIDATES:
        for rerank_candidates in RERANK_CANDIDATES:
            if rerank_candidates < current.final_k:
                continue
            for cap in MAX_PER_SECTION:
                for weight in WEIGHTS_DENSE:
                    settings = replace(
                        current,
                        mode="hybrid",
                        use_reranker=True,
                        k_dense=k,
                        k_sparse=k,
                        rerank_candidates=rerank_candidates,
                        weight_dense=weight,
                        weight_sparse=round(1 - weight, 10),
                        max_per_section=cap,
                    )
                    row = SweepSetting("grid", "hybrid", True, settings)
                    if (key := _effective_key(row)) not in seen:
                        seen.add(key)
                        rows.append(row)
    references = [
        SweepSetting("reference", mode, rerank, replace(current, mode=mode, use_reranker=rerank))
        for mode in MODES
        for rerank in (True, False)
    ]
    return rows, references


def _changes(setting: SweepSetting, current: SweepSetting) -> int:
    """How many settings differ from the current ones. Weights count only where they matter."""
    a, b = setting.settings, current.settings
    changed = [
        setting.mode != current.mode,
        setting.rerank != current.rerank,
        a.k_dense != b.k_dense,
        a.k_sparse != b.k_sparse,
        a.rerank_candidates != b.rerank_candidates,
        a.max_per_section != b.max_per_section,
    ]
    if setting.weights_matter or current.weights_matter:
        changed.append(a.weight_dense != b.weight_dense or a.weight_sparse != b.weight_sparse)
    return sum(changed)


def run_sweep(
    questions: Sequence[Question],
    retriever: Any,
    strategy: str,
    current: RetrievalConfig,
    progress: Callable[[str], None] = lambda message: None,
) -> SweepReport:
    """Score every grid and reference row on the answerable dev questions. No LLM calls.

    Raises `ValueError` if any question is not in the dev split: settings chosen on test
    questions would make the test results meaningless.
    """
    if not_dev := [q.id for q in questions if q.split != "dev"]:
        raise ValueError(f"the sweep uses only the dev split; not dev: {not_dev}")
    answerable = [q for q in questions if q.evidence]
    if not answerable:
        raise ValueError("no answerable dev questions to sweep on")
    grid, references = build_grid(current)
    current_row = grid[0]

    def score(setting: SweepSetting) -> SweepResult:
        hits, rr = 0, 0.0
        for q in answerable:
            result = retriever.retrieve(
                q.question, setting.mode, strategy, rerank=setting.rerank, settings=setting.settings
            )
            scored = score_question(q, result.chunks)
            hits += scored.hit
            rr += scored.rr
        n = len(answerable)
        return SweepResult(setting, hits, n, rr / n, _changes(setting, current_row))

    results = []
    for number, setting in enumerate([*grid, *references], start=1):
        progress(f"row {number} of {len(grid) + len(references)}")
        results.append(score(setting))
    scored_grid, scored_references = results[: len(grid)], results[len(grid) :]
    ordered = sorted(
        scored_grid,
        key=lambda r: (-r.score[0], -r.score[1], r.setting.kind != "current", r.changes),
    )
    best, current_result = ordered[0], scored_grid[0]
    ties = sum(r.score == best.score for r in ordered)
    # One question is the smallest real difference; anything less is noise on a dev split.
    better = best.setting.kind != "current" and best.hits >= current_result.hits + 1
    return SweepReport(ordered, scored_references, current_result, best if better else None, ties)


def _weight_cell(setting: SweepSetting) -> str:
    return f"{setting.settings.weight_dense:g}" if setting.weights_matter else "any"


def _k_cell(settings: RetrievalConfig) -> str:
    if settings.k_dense == settings.k_sparse:
        return str(settings.k_dense)
    return f"{settings.k_dense}/{settings.k_sparse}"


def recommended_changes(report: SweepReport) -> dict[str, Any]:
    """The `retrieval.*` values to copy into `config.yaml`, or `{}` to keep the current ones."""
    if report.recommended is None:
        return {}
    new, old = report.recommended.setting, report.current.setting
    names = ["k_dense", "k_sparse", "rerank_candidates", "max_per_section"]
    if new.weights_matter:
        names += ["weight_dense", "weight_sparse"]
    changes = {
        name: getattr(new.settings, name)
        for name in names
        if getattr(new.settings, name) != getattr(old.settings, name)
    }
    if new.mode != old.mode:
        changes["mode"] = new.mode
    if new.rerank != old.rerank:
        changes["use_reranker"] = new.rerank
    return changes


def render_sweep(report: SweepReport, strategy: str, precision: str | None) -> str:
    """The sweep as Markdown: candidate rows best first, the decision, then reference rows."""
    n = report.current.total
    out = [
        f"# Retrieval sweep: {strategy} strategy, dev split",
        "",
        f"{n} answerable dev questions, so one question is {100 / n:.0f} points of hit@{K}. "
        f"Reranker precision: {precision or 'not loaded'}.",
        "`weight_dense` is `any` where the reranker sees every candidate, so the weights "
        "can't change the result.",
        "",
        "## Candidates (hybrid, reranking on)",
        "",
        f"| # | k_candidates | rerank_candidates | weight_dense | max_per_section "
        f"| hit@{K} | mrr@{K} | hits | |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for rank, r in enumerate(report.candidates, start=1):
        s = r.setting.settings
        note = "current" if r.setting.kind == "current" else ""
        if r.setting.kind == "current" and (r.setting.mode != "hybrid" or not r.setting.rerank):
            note += f" ({r.setting.mode}, rerank {'on' if r.setting.rerank else 'off'})"
        out.append(
            f"| {rank} | {_k_cell(s)} | {s.rerank_candidates} | {_weight_cell(r.setting)} "
            f"| {s.max_per_section} | {r.hits / r.total:.2f} | {r.mrr:.3f} "
            f"| {r.hits}/{r.total} | {note} |"
        )
    out += ["", f"Rows tied with the best (same hits and MRR): {report.ties_with_best}.", ""]
    changes = recommended_changes(report)
    if report.recommended is not None and changes:
        out.append(
            f"**Recommendation: adopt row 1** ({report.recommended.hits}/{n} vs "
            f"{report.current.hits}/{n} now). Set in `config.yaml` under `retrieval`:"
        )
        out += ["", "```yaml", *(f"{name}: {value}" for name, value in changes.items()), "```"]
    else:
        best = report.candidates[0]
        out.append(
            f"**Recommendation: keep the current settings.** No row beats them by at least one "
            f"question (best {best.hits}/{n}, current {report.current.hits}/{n})."
        )
    out += [
        "",
        "## Reference rows (current settings, each mode)",
        "",
        f"| mode | rerank | hit@{K} | mrr@{K} | hits |",
        "|---|---|---|---|---|",
    ]
    for r in report.references:
        out.append(
            f"| {r.setting.mode} | {'on' if r.setting.rerank else 'off'} "
            f"| {r.hits / r.total:.2f} | {r.mrr:.3f} | {r.hits}/{r.total} |"
        )
    return "\n".join(out) + "\n"


def write_sweep(directory: Path, markdown: str, now: datetime | None = None) -> Path:
    """Write `<timestamp>-sweep.md`."""
    now = now or datetime.now()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{now.strftime('%Y%m%d-%H%M%S')}-sweep.md"
    path.write_text(markdown, encoding="utf-8")
    return path
