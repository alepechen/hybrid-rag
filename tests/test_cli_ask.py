from pathlib import Path

import pytest
from fake_chat import FakeChat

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
    result = Answer("It is 30 [1][3].", [1, 3], SOURCES, 0.8231, "answered", [])

    assert format_answer(result) == (
        "It is 30 [1][3].\n"
        "\n"
        "Sources:\n"
        "[1] a.md › Config > Timeouts\n"
        "[3] c.md\n"
        "\n"
        "Also retrieved:\n"
        "[2] b.pdf (p. 3)\n"
        "\n"
        "confidence: 0.82"
    )


def test_answer_output_shows_warnings_and_no_cited_sources() -> None:
    result = Answer("It is 30.", [], SOURCES[:1], 0.4, "answered", ["the answer has no citations"])

    assert format_answer(result) == (
        "It is 30.\n"
        "\n"
        "warning: the answer has no citations\n"
        "Sources:\n"
        "(none)\n"
        "\n"
        "Also retrieved:\n"
        "[1] a.md › Config > Timeouts\n"
        "\n"
        "confidence: 0.40"
    )


def test_refusal_lists_its_places_to_check_under_sources() -> None:
    result = Answer("I don't know.", [], SOURCES[:2], 0.1, "insufficient_context", [])

    out = format_answer(result)

    assert "Sources:\n[1] a.md › Config > Timeouts\n[2] b.pdf (p. 3)\n" in out
    assert "Also retrieved" not in out


def test_answer_output_shows_the_confidence_breakdown() -> None:
    breakdown = {
        "retrieval": 0.9,
        "citation_coverage": 0.5,
        "completeness": 1.0,
        "composite": 0.7,
    }
    result = Answer("It is 30 [1].", [1], SOURCES, 0.7, "answered", [], breakdown)

    assert format_answer(result).endswith(
        "confidence: 0.70 (retrieval 0.90, citations 0.50, completeness 1.00)"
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

    def make_chat(config):
        chat = FakeChat()
        chat.replies = queue  # popped by each call, so a test can add replies and errors
        return chat

    monkeypatch.setattr(pipeline, "Retriever", FakeRetriever)
    monkeypatch.setattr(llm_module, "make_chat", make_chat)
    return queue


@pytest.mark.parametrize(("flags", "has_table"), [(["--debug"], True), ([], False)])
def test_ask_prints_the_answer_sources_and_confidence(replies, capsys, flags, has_table) -> None:
    replies.append("It is 30 [1].")

    assert main(["ask", "q?", *flags]) == 0

    out = capsys.readouterr().out
    assert "It is 30 [1].\n\nSources:\n[1] a.md" in out
    assert out.endswith("confidence: 0.75 (retrieval 0.90, citations 1.00, completeness 0.00)\n")
    assert ("section or page" in out) == has_table


def test_ask_reports_llm_errors_without_a_traceback(replies, capsys) -> None:
    replies.append(LLMError("the model returned no text"))

    assert main(["ask", "q?"]) == 1
    assert "error: the model returned no text" in capsys.readouterr().err


def test_ask_rejects_an_empty_question(replies, capsys) -> None:
    assert main(["ask", "  "]) == 1
    assert "question is empty" in capsys.readouterr().err


def test_structured_refusal_output() -> None:
    refusal = {
        "found": ["max_retries is mentioned"],
        "missing": ["its default value"],
        "check_manually": ["a.md", "other.md"],
    }
    result = Answer(
        "I don't know based on the provided documents.",
        [],
        SOURCES,
        0.55,
        "insufficient_context",
        [],
        {"retrieval": 0.55},
        refusal,
    )

    assert format_answer(result) == (
        "I don't know based on the provided documents.\n"
        "\n"
        "Found:\n"
        "- max_retries is mentioned\n"
        "Missing:\n"
        "- its default value\n"
        "Check manually:\n"
        "- a.md › Config > Timeouts\n"
        "- other.md\n"
        "\n"
        "confidence: 0.55"
    )


def test_gate_refusal_output_has_only_places_to_check() -> None:
    refusal = {"found": [], "missing": [], "check_manually": ["a.md", "b.pdf"]}
    result = Answer("No.", [], SOURCES[:2], 0.1, "insufficient_context", [], {}, refusal)

    assert format_answer(result) == (
        "No.\n\nCheck manually:\n- a.md › Config > Timeouts\n- b.pdf (p. 3)\n\nconfidence: 0.10"
    )


def test_answer_without_retrieval_confidence_shows_n_a() -> None:
    from rag.models import Answer

    breakdown = {"citation_coverage": 0.5, "completeness": 1.0, "composite": 0.7}
    result = Answer("It is 3 [1].", [1], [], 0.7, "answered", [], breakdown)

    assert format_answer(result).endswith(
        "confidence: 0.70 (retrieval n/a, citations 0.50, completeness 1.00)"
    )
