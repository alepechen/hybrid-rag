"""Confidence gate and answer assembly (Task 3)."""

from collections.abc import Sequence

from rag.config import Config
from rag.generate.llm import LLM
from rag.generate.prompt import SYSTEM_PROMPT, build_user_message
from rag.models import Answer, ScoredChunk
from rag.retrieve.pipeline import Retriever

REFUSAL = "I don't know based on the provided documents."
# A reply that starts like this is the model saying the context has no answer.
REFUSAL_PREFIX = "I don't know"


def answer(question: str, config: Config, retriever: Retriever, llm: LLM) -> Answer:
    """Retrieve chunks for `question` and answer it, unless retrieval is too weak.

    Below `reranker.min_confidence`, or with no chunks at all, this returns a refusal
    without calling the LLM. That refusal's `sources` are places to check manually.
    Otherwise `sources` holds every chunk sent to the LLM, so `[n]` in the text is
    `sources[n - 1]`. `citations` and `warnings` are left empty for now.
    """
    result = retriever.retrieve(question, config.retrieval.mode, config.chunking.strategy)
    if not result.chunks or result.confidence < config.reranker.min_confidence:
        return Answer(
            text=REFUSAL,
            citations=[],
            sources=_closest_places(result.chunks, config.reranker.fallback_sources),
            confidence=result.confidence,
            status="insufficient_context",
            warnings=[],
        )
    reply = llm.complete(SYSTEM_PROMPT, build_user_message(question, result.chunks))
    return Answer(
        text=reply,
        citations=[],
        sources=result.chunks,
        confidence=result.confidence,
        status="insufficient_context" if reply.startswith(REFUSAL_PREFIX) else "answered",
        warnings=[],
    )


def _closest_places(chunks: Sequence[ScoredChunk], limit: int) -> list[ScoredChunk]:
    """The best chunk from each of the first `limit` places, in retrieval order.

    A place is a file plus section or page. A long section is split into several chunks,
    which would otherwise list the same place more than once.
    """
    places: dict[tuple[str, str | None, int | None], ScoredChunk] = {}
    for result in chunks:
        places.setdefault((result.chunk.source, result.chunk.section, result.chunk.page), result)
    return list(places.values())[:limit]
