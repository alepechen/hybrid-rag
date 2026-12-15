"""Retrieval metrics: hit@k and MRR@k against labelled evidence. No I/O, no models."""

from collections.abc import Sequence
from dataclasses import dataclass

from rag.eval.questions import Evidence, Question, normalize_phrase
from rag.models import ScoredChunk

K = 5


@dataclass(frozen=True)
class QuestionScore:
    """How one question did in one retrieval setting.

    `evidence_ranks` holds, for each evidence item, the rank (from 1) of the first of the
    top-k chunks that matches it, or `None`. `hit` is true when every item was found, so a
    `multi_section` question needs all of its evidence. `rr` is 1 / the rank by which all
    evidence had been seen: for a single item, the usual reciprocal rank. 0 if not a hit.
    """

    id: str
    type: str
    hit: bool
    rr: float
    evidence_ranks: list[int | None]


@dataclass(frozen=True)
class Summary:
    hit: float
    mrr: float
    count: int


def is_relevant(chunk: ScoredChunk, evidence: Evidence) -> bool:
    """Same source file, and the chunk text contains the phrase (case and spacing ignored)."""
    return chunk.chunk.source == evidence.source and normalize_phrase(
        evidence.contains
    ) in normalize_phrase(chunk.chunk.text)


def score_question(question: Question, chunks: Sequence[ScoredChunk], k: int = K) -> QuestionScore:
    """Score the first `k` of `chunks` (best first) for an answerable question."""
    if not question.evidence:
        raise ValueError(f"{question.id} has no evidence; unanswerable questions have no score")
    top = chunks[:k]
    ranks: list[int | None] = []
    for item in question.evidence:
        ranks.append(next((i for i, c in enumerate(top, 1) if is_relevant(c, item)), None))
    found = [r for r in ranks if r is not None]
    hit = len(found) == len(ranks)
    return QuestionScore(
        id=question.id,
        type=question.type,
        hit=hit,
        rr=1 / max(found) if hit else 0.0,
        evidence_ranks=ranks,
    )


def summarize(scores: Sequence[QuestionScore]) -> Summary:
    """Mean hit@k and MRR@k. An empty list gives zeros."""
    if not scores:
        return Summary(0.0, 0.0, 0)
    n = len(scores)
    return Summary(sum(s.hit for s in scores) / n, sum(s.rr for s in scores) / n, n)


def summarize_by_type(scores: Sequence[QuestionScore]) -> dict[str, Summary]:
    types = sorted({s.type for s in scores})
    return {t: summarize([s for s in scores if s.type == t]) for t in types}
