"""Confidence gate and answer assembly (Task 3)."""

from collections.abc import Sequence

from rag import tracing
from rag.config import Config
from rag.generate.citations import check_citations
from rag.generate.confidence import score_answer
from rag.generate.llm import LLM
from rag.generate.prompt import SYSTEM_PROMPT, build_user_message
from rag.models import Answer, ScoredChunk
from rag.retrieve.pipeline import Retriever

REFUSAL = "I don't know based on the provided documents."
# A reply that starts like this is the model saying the context has no answer.
REFUSAL_PREFIX = "I don't know"


@tracing.observe("answer")
def answer(question: str, config: Config, retriever: Retriever, llm: LLM) -> Answer:
    """Retrieve chunks for `question` and answer it, unless retrieval is too weak.

    Below `reranker.min_confidence`, or with no chunks at all, this returns a refusal
    without calling the LLM. That refusal's `sources` are places to check manually.
    Otherwise `sources` holds every chunk sent to the LLM, so `[n]` in the text is
    `sources[n - 1]`. A real answer is then checked (see `check_citations`): `citations`
    lists the blocks it cites, `warnings` says what was wrong, and bad citation numbers
    are removed from `text`. `confidence` is then the composite of retrieval confidence, citation
    coverage and completeness (see `score_answer`). A refusal has neither, and keeps the
    retrieval confidence.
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
        if not confidence_gate(result.confidence, len(result.chunks), config):
            final = Answer(
                text=REFUSAL,
                citations=[],
                sources=_closest_places(result.chunks, config.reranker.fallback_sources),
                confidence=result.confidence,
                status="insufficient_context",
                warnings=[],
                confidence_breakdown={"retrieval": result.confidence},
            )
        else:
            reply = llm.complete(SYSTEM_PROMPT, build_user_message(question, result.chunks))
            if reply.startswith(REFUSAL_PREFIX):
                final = Answer(
                    reply,
                    [],
                    result.chunks,
                    result.confidence,
                    "insufficient_context",
                    [],
                    {"retrieval": result.confidence},
                )
            else:
                checked = check_citations(reply, len(result.chunks))
                scores = score_answer(question, checked.text, result.confidence, config.confidence)
                final = Answer(
                    text=checked.text,
                    citations=checked.citations,
                    sources=result.chunks,
                    confidence=scores["composite"],
                    status="answered",
                    warnings=checked.warnings,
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
                "sources": tracing.chunk_summaries(final.sources),
            }
        )
        return final


@tracing.observe("confidence_gate")
def confidence_gate(confidence: float, chunk_count: int, config: Config) -> bool:
    """True if retrieval is strong enough to call the LLM; False means refuse.

    Refuses with no chunks at all, or a confidence below `reranker.min_confidence`.
    """
    passed = chunk_count > 0 and confidence >= config.reranker.min_confidence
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
