from pathlib import Path

import pytest

from rag.cli import format_answer, main
from rag.generate import llm as llm_module
from rag.generate.llm import LLMError
from rag.models import Answer, Chunk, ScoredChunk
from rag.retrieve import pipeline
from rag.retrieve.pipeline import RetrievalResult


def scored(source: str, section: str | None = None, page: int | None = None) -> ScoredChunk:
    chunk = Chunk("id", "Body", source, section, page, 0, "headers", "hash")
    return ScoredChunk(chunk, 0.5, {"dense": 1})


SOURCES = [scored("a.md", "Config > Timeouts"), scored("b.pdf", page=3), scored("c.md")]


def test_answer_output() -> None:
    result = Answer("It is 30 [1].", [], SOURCES, 0.8231, "answered", [])

    assert format_answer(result) == (
        "It is 30 [1].\n"
        "\n"
        "Sources:\n"
        "[1] a.md › Config > Timeouts\n"
        "[2] b.pdf (p. 3)\n"
        "[3] c.md\n"
        "\n"
        "confidence: 0.82"
    )


def test_answer_output_without_sources() -> None:
    result = Answer("No.", [], [], 0.0, "insufficient_context", [])

    assert "Sources:\n(none)\n" in format_answer(result)


class FakeRetriever:
    confidence = 0.9

    def __init__(self, config) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        pass

    def retrieve(self, question: str, mode: str, strategy: str) -> RetrievalResult:
        return RetrievalResult(SOURCES, self.confidence)


@pytest.fixture
def replies(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str | Exception]:
    """What the fake LLM returns or raises, in turn. Retrieval is faked too."""
    queue: list[str | Exception] = []

    def complete(self, system: str, user: str) -> str:
        outcome = queue.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(pipeline, "Retriever", FakeRetriever)
    monkeypatch.setattr(llm_module.LLM, "complete", complete)
    return queue


@pytest.mark.parametrize(("flags", "has_table"), [(["--debug"], True), ([], False)])
def test_ask_prints_the_answer_sources_and_confidence(replies, capsys, flags, has_table) -> None:
    replies.append("It is 30 [1].")

    assert main(["ask", "q?", *flags]) == 0

    out = capsys.readouterr().out
    assert "It is 30 [1].\n\nSources:\n[1] a.md" in out
    assert out.endswith("confidence: 0.90\n")
    assert ("section or page" in out) == has_table


def test_ask_reports_llm_errors_without_a_traceback(replies, capsys) -> None:
    replies.append(LLMError("the model returned no text"))

    assert main(["ask", "q?"]) == 1
    assert "error: the model returned no text" in capsys.readouterr().err


def test_ask_rejects_an_empty_question(replies, capsys) -> None:
    assert main(["ask", "  "]) == 1
    assert "question is empty" in capsys.readouterr().err
