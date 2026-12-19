"""Cross-encoder reranker."""

import logging
import math
import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING

from rag import tracing
from rag.models import ScoredChunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# Guards loading and switching models, so threads that arrive together share one copy.
_lock = threading.Lock()
_models: dict[tuple[str, str], "CrossEncoder"] = {}


def load_model(model_name: str, revision: str) -> "CrossEncoder":
    """Load a cross-encoder on first use, once per process, on the CPU in float32.

    `revision` pins the model's weights to one commit on the Hugging Face Hub, so a new
    upload can't silently change the scores that `min_confidence` was tuned on. A model
    that turns out to need float64 is switched by `rerank` (see `_predict`).
    """
    key = (model_name, revision)
    with _lock:
        if key not in _models:
            # Imported here because it takes seconds, and most commands don't need it.
            from sentence_transformers import CrossEncoder

            # The CPU, because Apple's GPU backend has no float64 to fall back to.
            _models[key] = CrossEncoder(model_name, device="cpu", revision=revision)
        return _models[key]


def clear_models() -> None:
    """Forget the loaded models. For tests."""
    with _lock:
        _models.clear()


def sigmoid(score: float) -> float:
    """The logistic function, written so that large negative scores don't overflow."""
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exp = math.exp(score)
    return exp / (1.0 + exp)


def _raw_scores(model: "CrossEncoder", pairs: list[tuple[str, str]]) -> list[float]:
    # The identity keeps the raw logits whatever activation the model or library defaults to.
    scores = model.predict(pairs, activation_fn=lambda logits: logits, show_progress_bar=False)
    return [float(score) for score in scores]


def _predict(model: "CrossEncoder", model_name: str, pairs: list[tuple[str, str]]) -> list[float]:
    """Raw scores for `pairs`, switching the model to float64 if float32 gives NaN.

    In float32, this project's model returned only NaN on an arm64 Mac with macOS 13.7
    (torch 2.8 to 2.11), and correct scores in float64, which is about 3x slower. So
    float64 is used only where float32 fails, and from then on for that model.

    Runs under the lock, so no thread scores with weights that another is converting.
    The model already uses every CPU core, so running calls one at a time costs little.
    """
    with _lock:
        scores = _raw_scores(model, pairs)
        if not all(math.isfinite(score) for score in scores) and _dtype(model) != "float64":
            logger.warning(
                "Reranker '%s' gave NaN in float32; using float64 from now on", model_name
            )
            model.model.double()
            scores = _raw_scores(model, pairs)
    # NaN would pass a `confidence < threshold` check and scramble the sort, so fail loudly.
    if not all(math.isfinite(score) for score in scores):
        raise RuntimeError(f"reranker '{model_name}' returned a score that is not a number")
    return scores


def _dtype(model: "CrossEncoder") -> str:
    """The weights' type, e.g. `float32`, read by name so that torch needn't be imported."""
    return str(model.model.dtype).removeprefix("torch.")


@tracing.observe("rerank")
def rerank(
    question: str,
    candidates: Sequence[ScoredChunk],
    model_name: str,
    revision: str,
    max_candidates: int,
    final_k: int,
    cache: dict[tuple[str, str], float] | None = None,
) -> list[ScoredChunk]:
    """Rescore the first `max_candidates` and return the `final_k` best, best first.

    `candidates` must be ordered best first. Each returned chunk's score is the sigmoid of
    the model's raw output, from 0 to 1, also recorded as `ranks["rerank"]`. The first
    chunk's score is the retrieval confidence. It is not a calibrated probability, so the
    threshold that uses it has to be tuned on real questions. Equal scores keep their
    incoming order.

    `cache` maps `(question, chunk id)` to a raw score. Pairs found there are not scored
    again, and new scores are added to it. It is for the sweep, which reranks the same
    pairs many times with one model in one thread; don't share one between threads.
    """
    if max_candidates < 1 or final_k < 1:
        raise ValueError("max_candidates and final_k must be at least 1")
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
        return []

    raw = _cached_scores(question, pool, model_name, revision, {} if cache is None else cache)
    scores = [sigmoid(score) for score in raw]
    ordered = sorted(zip(pool, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    chunks = [
        ScoredChunk(chunk=old.chunk, score=score, ranks={**old.ranks, "rerank": score})
        for old, score in ordered[:final_k]
    ]
    tracing.record(
        output={"chunks": tracing.chunk_summaries(chunks), "confidence": chunks[0].score}
    )
    return chunks


def _cached_scores(
    question: str,
    pool: Sequence[ScoredChunk],
    model_name: str,
    revision: str,
    cache: dict[tuple[str, str], float],
) -> list[float]:
    """Raw scores for the pool, scoring only the pairs that `cache` doesn't hold."""
    missing = [c for c in pool if (question, c.chunk.id) not in cache]
    if missing:
        model = load_model(model_name, revision)
        raw = _predict(model, model_name, [(question, c.chunk.text) for c in missing])
        for candidate, score in zip(missing, raw, strict=True):
            cache[(question, candidate.chunk.id)] = score
    return [cache[(question, c.chunk.id)] for c in pool]


def loaded_precision(model_name: str, revision: str) -> str | None:
    """The weights' type of a loaded model (`float32` or `float64`), or `None` if not loaded."""
    with _lock:
        model = _models.get((model_name, revision))
        return _dtype(model) if model is not None else None
