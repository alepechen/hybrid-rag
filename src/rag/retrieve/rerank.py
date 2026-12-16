"""Cross-encoder reranker."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

from rag import tracing
from rag.models import ScoredChunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


@dataclass
class RerankResult:
    """The best chunks, and the top chunk's score as the confidence (0 if there are none).

    The confidence runs from 0 to 1. It is not a calibrated probability, so the threshold
    that uses it has to be tuned on real questions.
    """

    chunks: list[ScoredChunk]
    confidence: float


@cache
def load_model(model_name: str) -> "CrossEncoder":
    """Load a cross-encoder on first use, once per process.

    It runs on the CPU in float64. In float32, this model returned only NaN on an arm64
    Mac with macOS 13.7 (torch 2.8 to 2.11). float64 gave correct scores there, about 3x
    slower. Apple's GPU backend has no float64, hence the fixed device.
    """
    # Imported here because it takes seconds, and most commands don't need it.
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, device="cpu")
    model.model.double()
    return model


@tracing.observe("rerank")
def rerank(
    question: str,
    candidates: Sequence[ScoredChunk],
    model_name: str,
    max_candidates: int,
    final_k: int,
) -> RerankResult:
    """Rescore the first `max_candidates` and keep the `final_k` best.

    `candidates` must be ordered best first. Each returned chunk's score is the sigmoid of
    the model's raw output, also recorded as `ranks["rerank"]`. Equal scores keep their
    incoming order.
    """
    pool = list(candidates[:max_candidates])
    tracing.record(
        input={
            "question": question,
            "model": model_name,
            "candidates": len(pool),
            "final_k": final_k,
        }
    )
    if not pool:
        tracing.record(output={"chunks": [], "confidence": 0.0})
        return RerankResult(chunks=[], confidence=0.0)

    from torch import nn

    # Naming the activation fixes the 0-1 scale whatever the model or library defaults to.
    # Don't apply another sigmoid to these scores.
    scores = load_model(model_name).predict(
        [(question, candidate.chunk.text) for candidate in pool],
        activation_fn=nn.Sigmoid(),
        show_progress_bar=False,
    )
    scores = [float(score) for score in scores]
    # NaN would pass a `confidence < threshold` check and scramble the sort, so fail loudly.
    if not all(math.isfinite(score) for score in scores):
        raise RuntimeError(f"reranker '{model_name}' returned a score that is not a number")
    ordered = sorted(zip(pool, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    chunks = [
        ScoredChunk(chunk=old.chunk, score=score, ranks={**old.ranks, "rerank": score})
        for old, score in ordered[:final_k]
    ]
    confidence = chunks[0].score if chunks else 0.0
    tracing.record(output={"chunks": tracing.chunk_summaries(chunks), "confidence": confidence})
    return RerankResult(chunks=chunks, confidence=confidence)
