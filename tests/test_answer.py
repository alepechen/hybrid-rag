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
    assert result == Answer(
        REFUSAL,
        [],
        chunks[:3],
        0.49,
        "insufficient_context",
        [],
        {"retrieval": 0.49},
        {"found": [], "missing": [], "check_manually": ["a.md", "b.md", "c.md"]},
    )
    assert retriever.calls == [(QUESTION, "hybrid", "headers")]


@pytest.mark.parametrize("confidence", [0.5, 0.9])
def test_confidence_at_or_above_the_threshold_calls_the_llm(
    config: Config, confidence: float
) -> None:
    chunks = [scored("a.md")]
    llm = FakeLLM()

    result = answer(QUESTION, config, FakeRetriever(RetrievalResult(chunks, confidence)), llm)

    assert llm.calls == [(SYSTEM_PROMPT, build_user_message(QUESTION, chunks))]
    # Retrieval counts 0.5, the one cited sentence 0.3, and "max_retries" is never mentioned.
    expected = 0.5 * confidence + 0.3
    assert result == Answer(
        "It is 3 [1].",
        [1],
        chunks,
        pytest.approx(expected),
        "answered",
        [],
        {
            "retrieval": confidence,
            "citation_coverage": 1.0,
            "completeness": 0.0,
            "composite": pytest.approx(expected),
        },
    )


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        (REFUSAL, "insufficient_context"),
        ("I don't know. The blocks cover something else.", "insufficient_context"),
        ("The docs say I don't know is the default [1].", "answered"),
        ("I don\u2019t know based on the provided documents.", "insufficient_context"),
        ("i don't know.", "insufficient_context"),
        ("  I DON'T KNOW.", "insufficient_context"),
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


def test_answer_cites_only_valid_blocks_and_fills_citations_and_warnings(config: Config) -> None:
    chunks = [scored("a.md"), scored("b.md"), scored("c.md")]
    reply = "It is 3 [2][9]. It is 4 [7]. It is 5."

    result = answer(QUESTION, config, FakeRetriever(RetrievalResult(chunks, 0.8)), FakeLLM(reply))

    assert result.text == "It is 3 [2]. It is 4. It is 5."
    assert result.citations == [2]
    assert result.warnings == [
        "removed citation(s) [7], [9]: no such source",
        "2 sentence(s) state something without a citation",
    ]
    assert result.confidence_breakdown["retrieval"] == 0.8
    assert result.confidence_breakdown["citation_coverage"] == pytest.approx(1 / 3)
    assert result.sources == chunks  # `[n]` still means `sources[n - 1]`


def test_answer_without_citations_scores_zero_citation_coverage(config: Config) -> None:
    result = answer(
        QUESTION, config, FakeRetriever(RetrievalResult([scored("a.md")], 0.8)), FakeLLM("It is 3.")
    )

    assert (result.status, result.citations) == ("answered", [])
    assert result.warnings == ["the answer has no citations"]
    assert result.confidence_breakdown["citation_coverage"] == 0.0
    assert result.confidence == pytest.approx(0.5 * 0.8)


def test_llm_refusal_is_not_checked_for_citations(config: Config) -> None:
    result = answer(
        QUESTION, config, FakeRetriever(RetrievalResult([scored("a.md")], 0.8)), FakeLLM(REFUSAL)
    )

    assert (result.status, result.warnings, result.confidence) == ("insufficient_context", [], 0.8)
    assert result.confidence_breakdown == {"retrieval": 0.8}


REFUSAL_JSON = (
    '{"found": ["max_retries exists"], "missing": ["its default"], '
    '"check_manually": ["b.md", "ghost.md", "b.md"]}'
)


def test_json_refusal_fills_the_structure_and_drops_unknown_files(config: Config) -> None:
    chunks = [scored("a.md"), scored("b.md")]

    result = answer(
        QUESTION, config, FakeRetriever(RetrievalResult(chunks, 0.8)), FakeLLM(REFUSAL_JSON)
    )

    assert (result.status, result.text, result.confidence) == ("insufficient_context", REFUSAL, 0.8)
    assert result.refusal == {
        "found": ["max_retries exists"],
        "missing": ["its default"],
        "check_manually": ["b.md"],
    }
    assert (result.citations, result.warnings, result.sources) == ([], [], chunks)


def test_json_refusal_with_no_known_files_falls_back_to_the_closest_places(config: Config) -> None:
    reply = '{"found": [], "missing": ["x"], "check_manually": ["ghost.md"]}'
    chunks = [scored("a.md", "Setup"), scored("a.md", "Usage"), scored("b.md")]

    result = answer(QUESTION, config, FakeRetriever(RetrievalResult(chunks, 0.8)), FakeLLM(reply))

    assert result.refusal["check_manually"] == ["a.md", "b.md"]


def test_fenced_json_refusal_is_accepted(config: Config) -> None:
    reply = f"```json\n{REFUSAL_JSON}\n```"

    result = answer(
        QUESTION, config, FakeRetriever(RetrievalResult([scored("b.md")], 0.8)), FakeLLM(reply)
    )

    assert result.status == "insufficient_context" and result.refusal is not None


def test_invalid_refusal_json_falls_back_to_the_string_check(config: Config) -> None:
    retriever = FakeRetriever(RetrievalResult([scored("a.md")], 0.8))
    old_style = "I don't know. Maybe " + '{"found": 1}.'

    refused = answer(QUESTION, config, retriever, FakeLLM(old_style))
    broken = answer(QUESTION, config, retriever, FakeLLM('{"found": [}'))

    assert (refused.status, refused.text, refused.refusal) == (
        "insufficient_context",
        old_style,
        None,
    )
    # Not JSON and not an "I don't know": it is treated as an ordinary, uncited answer.
    assert (broken.status, broken.refusal) == ("answered", None)
    assert broken.warnings == ["the answer has no citations"]


def test_without_a_retrieval_confidence_the_gate_only_needs_chunks(config: Config) -> None:
    llm = FakeLLM("It is 3 [1].")

    result = answer(QUESTION, config, FakeRetriever(RetrievalResult([scored("a.md")], None)), llm)

    assert len(llm.calls) == 1
    assert result.status == "answered"
    assert "reranker off" in result.warnings[-1]
    assert "retrieval" not in result.confidence_breakdown
    assert result.confidence == result.confidence_breakdown["composite"]


def test_without_a_retrieval_confidence_no_chunks_still_refuses(config: Config) -> None:
    llm = FakeLLM()

    result = answer(QUESTION, config, FakeRetriever(RetrievalResult([], None)), llm)

    assert llm.calls == []
    assert (result.status, result.confidence, result.confidence_breakdown) == (
        "insufficient_context",
        0.0,
        {},
    )
