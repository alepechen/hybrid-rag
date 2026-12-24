"""Confidence gate and answer assembly (Task 3)."""

from collections.abc import Sequence
from typing import Any

from rag import tracing
from rag.config import Config
from rag.generate.citations import check_citations
from rag.generate.confidence import score_answer
from rag.generate.llm import complete
from rag.generate.prompt import SYSTEM_PROMPT, build_user_message
from rag.generate.refusal import parse_refusal
from rag.models import Answer, ScoredChunk
from rag.retrieve.pipeline import Retriever

REFUSAL = "I don't know based on the provided documents."
# An older-style reply that starts like this is also the model saying the context has no answer.
REFUSAL_PREFIX = "I don't know"
NO_CONFIDENCE_WARNING = (
    "reranker off: there is no retrieval confidence, so the gate only checked that "
    "chunks were found"
)


@tracing.observe("answer")
def answer(question: str, config: Config, retriever: Retriever, chat: Any) -> Answer:
    """Retrieve chunks for `question` and answer it, unless retrieval is too weak.

    Below `reranker.min_confidence`, or with no chunks at all, this returns a refusal
    without calling the LLM. That refusal's `sources` are places to check manually.
    Otherwise `sources` holds every chunk sent to the LLM, so `[n]` in the text is
    `sources[n - 1]`. A real answer is then checked (see `check_citations`): `citations`
    lists the blocks it cites, `warnings` says what was wrong, and bad citation numbers
    are removed from `text`. `confidence` is then the composite of retrieval confidence, citation
    coverage and completeness (see `score_answer`). A refusal has neither, and keeps the
    retrieval confidence.

    With reranking off there is no retrieval confidence. The gate then refuses only when
    nothing was retrieved, the answer carries a warning that says so, the composite leaves
    retrieval out, and a refusal's `confidence` is 0.

    A refusal carries `refusal`: what was found, what is missing and which files to check.
    The gate fills only `check_manually`. The LLM fills all three, as JSON; if its reply is
    not valid JSON but starts with "I don't know" (see `is_plain_refusal`), the refusal is
    plain and `refusal` is `None`.
    """
    with tracing.trace_metadata():
        tracing.record(
            input={
                "question": question,
                "mode": config.retrieval.mode,
                "strategy": config.chunking.strategy,
                "final_k": config.retrieval.final_k,
            }
        )
        result = retriever.retrieve(question, config.retrieval.mode, config.chunking.strategy)
        retrieval = result.confidence
        # A refusal's confidence is the retrieval one; 0 when there is none.
        refusal_confidence = 0.0 if retrieval is None else retrieval
        breakdown = {} if retrieval is None else {"retrieval": retrieval}
        warnings = [NO_CONFIDENCE_WARNING] if retrieval is None else []
        if not confidence_gate(retrieval, len(result.chunks), config):
            places = _closest_places(result.chunks, config.reranker.fallback_sources)
            final = Answer(
                text=REFUSAL,
                citations=[],
                sources=places,
                confidence=refusal_confidence,
                status="insufficient_context",
                warnings=warnings,
                confidence_breakdown=breakdown,
                refusal={"found": [], "missing": [], "check_manually": _file_names(places)},
            )
        else:
            reply = complete(chat, SYSTEM_PROMPT, build_user_message(question, result.chunks))
            refusal = parse_refusal(reply)
            if refusal is not None or is_plain_refusal(reply):
                if refusal is not None:
                    refusal["check_manually"] = _known_files(refusal, result.chunks, config)
                final = Answer(
                    REFUSAL if refusal is not None else reply,
                    [],
                    result.chunks,
                    refusal_confidence,
                    "insufficient_context",
                    warnings,
                    breakdown,
                    refusal,
                )
            else:
                checked = check_citations(reply, len(result.chunks))
                scores = score_answer(question, checked.text, retrieval, config.confidence)
                final = Answer(
                    text=checked.text,
                    citations=checked.citations,
                    sources=result.chunks,
                    confidence=scores["composite"],
                    status="answered",
                    warnings=[*checked.warnings, *warnings],
                    confidence_breakdown=scores,
                )
        tracing.record(
            output={
                "text": final.text,
                "status": final.status,
                "confidence": final.confidence,
                "confidence_breakdown": final.confidence_breakdown,
                "citations": final.citations,
                "warnings": final.warnings,
                "refusal": final.refusal,
                "sources": tracing.chunk_summaries(final.sources),
            }
        )
        return final


def is_plain_refusal(reply: str) -> bool:
    """Whether the reply starts with "I don't know", in any case and with any apostrophe.

    Models often write the typographic `’` (U+2019) instead of `'`.
    """
    normalized = reply.lstrip().replace("’", "'").replace("ʼ", "'").casefold()
    return normalized.startswith(REFUSAL_PREFIX.casefold())


@tracing.observe("confidence_gate")
def confidence_gate(confidence: float | None, chunk_count: int, config: Config) -> bool:
    """True if retrieval is strong enough to call the LLM; False means refuse.

    Refuses with no chunks at all, or a confidence below `reranker.min_confidence`.
    A `None` confidence (reranking off) can't be compared, so only the chunk count counts.
    """
    strong = confidence is None or confidence >= config.reranker.min_confidence
    passed = chunk_count > 0 and strong
    tracing.record(
        input={"confidence": confidence, "min_confidence": config.reranker.min_confidence},
        output={"confidence": confidence, "decision": "answer" if passed else "refuse"},
    )
    return passed


def _closest_places(chunks: Sequence[ScoredChunk], limit: int) -> list[ScoredChunk]:
    """The best chunk from each of the first `limit` places, in retrieval order.

    A place is a file plus section or page. A long section is split into several chunks,
    which would otherwise list the same place more than once.
    """
    places: dict[tuple[str, str | None, int | None], ScoredChunk] = {}
    for result in chunks:
        places.setdefault((result.chunk.source, result.chunk.section, result.chunk.page), result)
    return list(places.values())[:limit]


def _file_names(chunks: Sequence[ScoredChunk]) -> list[str]:
    """The distinct source files of `chunks`, in order."""
    return list(dict.fromkeys(result.chunk.source for result in chunks))


def _known_files(
    refusal: dict[str, list[str]], chunks: Sequence[ScoredChunk], config: Config
) -> list[str]:
    """The model's `check_manually` files that were in the context, in its order.

    The model may name a file that doesn't exist. With none left, use the closest places.
    """
    known = set(_file_names(chunks))
    files = [name for name in dict.fromkeys(refusal["check_manually"]) if name in known]
    return files or _file_names(_closest_places(chunks, config.reranker.fallback_sources))
