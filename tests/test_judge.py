from pathlib import Path

import pytest

from rag.config import load_config
from rag.eval.judge import Judge, JudgeError, verify_citations
from rag.generate.citations import cited_sentences
from rag.models import Answer, Chunk, ScoredChunk


class FakeLLM:
    """Returns the next reply on each call and records the prompts."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.replies.pop(0)


def test_correctness_reads_the_score() -> None:
    assert Judge(FakeLLM('{"score": 2}')).correctness("q", "ref", "ans") == 2


def test_json_inside_a_code_fence_is_read() -> None:
    assert Judge(FakeLLM('```json\n{"score": 1}\n```')).correctness("q", "ref", "ans") == 1


@pytest.mark.parametrize("bad", ["not json", '{"other": 1}', '{"score": 3}', '{"score": true}'])
def test_an_unusable_reply_is_retried_once(bad: str) -> None:
    llm = FakeLLM(bad, '{"score": 0}')
    assert Judge(llm).correctness("q", "ref", "ans") == 0
    assert len(llm.calls) == 2


def test_two_unusable_replies_raise() -> None:
    llm = FakeLLM("nope", "still nope")
    with pytest.raises(JudgeError):
        Judge(llm).correctness("q", "ref", "ans")
    assert len(llm.calls) == 2


def test_faithful_and_its_context_prompt() -> None:
    llm = FakeLLM('{"faithful": false}')
    assert Judge(llm).faithful("answer", ["first", "second"]) is False
    assert "[1] first\n\n[2] second" in llm.calls[0][1]


def test_a_number_is_not_a_boolean_verdict() -> None:
    llm = FakeLLM('{"supported": 1}', '{"supported": true}')
    assert Judge(llm).citation_supported("s", "block") is True
    assert len(llm.calls) == 2


def test_cited_sentences_strip_the_marks() -> None:
    text = "It sets the header [1][3]. Plain sentence. Another one [2]."
    assert cited_sentences(text) == [("It sets the header.", [1, 3]), ("Another one.", [2])]


def _answer(text: str) -> Answer:
    sources = [
        ScoredChunk(Chunk(f"id{n}", f"block {n}", "a.md", None, None, n, "headers", "h"), 0.5, {})
        for n in (1, 2)
    ]
    return Answer(text, [1, 2], sources, 0.9, "answered", [])


def test_verify_adds_a_warning_for_each_unsupported_citation() -> None:
    llm = FakeLLM('{"supported": true}', '{"supported": false}')
    result = _answer("First fact [1]. Second fact [2].")
    added = verify_citations(result, Judge(llm))
    assert added == ["citation [2] does not support: Second fact."]
    assert result.warnings == added
    assert "block 2" in llm.calls[1][1]


def test_verify_leaves_a_refusal_alone() -> None:
    result = _answer("I don't know based on the provided documents.")
    assert verify_citations(result, Judge(FakeLLM())) == []


def test_from_config_uses_the_judge_model(config_path: Path) -> None:
    config = load_config(config_path)
    assert config.judge.model != config.generation.model
    settings = Judge.from_config(config)._llm.settings
    assert (settings.model, settings.temperature) == (config.judge.model, 0)
