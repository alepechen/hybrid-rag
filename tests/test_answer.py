from dataclasses import replace
from pathlib import Path

import pytest

from rag.config import Config, load_config
from rag.generate.answer import REFUSAL, answer
from rag.generate.prompt import SYSTEM_PROMPT, build_user_message
from rag.models import Answer, Chunk, ScoredChunk
from rag.retrieve.pipeline import RetrievalResult

QUESTION = "what is max_retries"


class FakeRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.calls: list[tuple[str, str, str]] = []

    def retrieve(self, question: str, mode: str, strategy: str) -> RetrievalResult:
        self.calls.append((question, mode, strategy))
        return self.result


class FakeLLM:
    def __init__(self, reply: str = "It is 3 [1].") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


@pytest.fixture
def config(config_path: Path) -> Config:
    config = load_config(config_path)
    return replace(
        config, reranker=replace(config.reranker, min_confidence=0.5, fallback_sources=3)
    )


def scored(source: str, section: str | None = None, page: int | None = None) -> ScoredChunk:
    chunk = Chunk("id", "text", source, section, page, 0, "headers", "hash")
    return ScoredChunk(chunk=chunk, score=0.1, ranks={})


def test_low_confidence_refuses_without_calling_the_llm(config: Config) -> None:
    chunks = [scored(name) for name in ["a.md", "b.md", "c.md", "d.md"]]
    retriever = FakeRetriever(RetrievalResult(chunks, 0.49))
    llm = FakeLLM()

    result = answer(QUESTION, config, retriever, llm)

    assert llm.calls == []
    assert result == Answer(REFUSAL, [], chunks[:3], 0.49, "insufficient_context", [])
    assert retriever.calls == [(QUESTION, "hybrid", "headers")]


@pytest.mark.parametrize("confidence", [0.5, 0.9])
def test_confidence_at_or_above_the_threshold_calls_the_llm(
    config: Config, confidence: float
) -> None:
    chunks = [scored("a.md")]
    llm = FakeLLM()

    result = answer(QUESTION, config, FakeRetriever(RetrievalResult(chunks, confidence)), llm)

    assert llm.calls == [(SYSTEM_PROMPT, build_user_message(QUESTION, chunks))]
    assert result == Answer("It is 3 [1].", [], chunks, confidence, "answered", [])


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        (REFUSAL, "insufficient_context"),
        ("I don't know. The blocks cover something else.", "insufficient_context"),
        ("The docs say I don't know is the default [1].", "answered"),
    ],
)
def test_status_depends_on_how_the_reply_starts(config: Config, reply: str, status: str) -> None:
    chunks = [scored(name) for name in ["a.md", "b.md", "c.md", "d.md"]]
    retriever = FakeRetriever(RetrievalResult(chunks, 0.9))

    result = answer(QUESTION, config, retriever, FakeLLM(reply))

    assert (result.status, result.text) == (status, reply)
    assert result.sources == chunks  # everything sent, even when the model refuses


def test_no_chunks_refuses_even_with_a_zero_threshold(config: Config) -> None:
    config = replace(config, reranker=replace(config.reranker, min_confidence=0.0))
    llm = FakeLLM()

    result = answer(QUESTION, config, FakeRetriever(RetrievalResult([], 0.0)), llm)

    assert llm.calls == []
    assert (result.status, result.sources) == ("insufficient_context", [])


def test_refusal_lists_each_place_once_in_retrieval_order(config: Config) -> None:
    chunks = [
        scored("a.md", "Setup"),
        scored("a.md", "Setup"),  # a second chunk of the same section
        scored("b.pdf", page=1),
        scored("b.pdf", page=2),
        scored("c.md", "Usage"),
    ]

    result = answer(QUESTION, config, FakeRetriever(RetrievalResult(chunks, 0.1)), FakeLLM())

    assert [id(s) for s in result.sources] == [id(chunks[i]) for i in (0, 2, 3)]
