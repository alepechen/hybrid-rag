"""The JSON form of an `Answer`, shared by `rag ask --json` and the API."""

from typing import Any

from rag.models import Answer, ScoredChunk


def source_to_dict(number: int, result: ScoredChunk, cited: bool) -> dict[str, Any]:
    """One source with its `[n]` number and where it came from. `ranks` is as in `ScoredChunk`."""
    chunk = result.chunk
    return {
        "number": number,
        "id": chunk.id,
        "source": chunk.source,
        "section": chunk.section,
        "page": chunk.page,
        "chunk_index": chunk.chunk_index,
        "strategy": chunk.strategy,
        "text": chunk.text,
        "score": result.score,
        "ranks": result.ranks,
        "cited": cited,
    }


def answer_to_dict(answer: Answer, trace_id: str | None = None) -> dict[str, Any]:
    """The answer as JSON-ready data. `trace_id` is the Langfuse trace, when tracing is on.

    Sources keep their prompt number, so `[n]` in `text` is the source with `number` n.
    """
    return {
        "text": answer.text,
        "status": answer.status,
        "citations": answer.citations,
        "confidence": answer.confidence,
        "confidence_breakdown": answer.confidence_breakdown,
        "refusal": answer.refusal,
        "warnings": answer.warnings,
        "sources": [
            source_to_dict(n, source, cited=n in answer.citations)
            for n, source in enumerate(answer.sources, start=1)
        ],
        "trace_id": trace_id,
    }
