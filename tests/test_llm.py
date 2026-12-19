import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from rag.config import ConfigError, load_config
from rag.generate.answer import answer
from rag.generate.llm import LLM, LLMError
from rag.models import Chunk, ScoredChunk
from rag.retrieve.pipeline import RetrievalResult


def reply(
    content: str | None = "An answer [1].", finish_reason: str | None = "stop"
) -> SimpleNamespace:
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


class FakeClient:
    """Stands in for `openai.OpenAI`. Each call returns or raises the next outcome."""

    def __init__(self, *outcomes: SimpleNamespace | Exception) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs) -> SimpleNamespace:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=httpx.Request("POST", "https://test.invalid"))


def auth_error() -> openai.AuthenticationError:
    request = httpx.Request("POST", "https://test.invalid")
    return openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=request), body=None
    )


def scored_chunk() -> ScoredChunk:
    return ScoredChunk(Chunk("id", "Body", "a.md", None, None, 0, "headers", "h"), 0.5, {})


def make_llm(config_path: Path, client: FakeClient, delays: list[float] | None = None) -> LLM:
    sleep = (delays if delays is not None else []).append
    return LLM(load_config(config_path).generation, lambda: client, sleep=sleep)


def test_sends_both_messages_with_the_configured_settings(config_path: Path) -> None:
    client = FakeClient(reply("  An answer [1].\n"))
    llm = make_llm(config_path, client)

    assert llm.complete("rules", "question") == "An answer [1]."

    settings = llm.settings
    assert client.calls == [
        {
            "model": settings.model,
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": "question"},
            ],
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "reasoning_effort": "low",
        }
    ]


def test_a_temporary_error_is_retried_once(config_path: Path) -> None:
    client = FakeClient(connection_error(), reply())
    delays: list[float] = []

    assert make_llm(config_path, client, delays).complete("s", "u") == "An answer [1]."
    assert (len(client.calls), delays) == (2, [1.0])


def test_failures_are_raised_after_the_single_retry(config_path: Path) -> None:
    client = FakeClient(*[connection_error() for _ in range(2)], reply())

    with pytest.raises(openai.APIConnectionError):
        make_llm(config_path, client).complete("s", "u")

    assert len(client.calls) == 2


def test_a_permanent_error_is_not_retried(config_path: Path) -> None:
    client = FakeClient(auth_error(), reply())

    with pytest.raises(openai.AuthenticationError):
        make_llm(config_path, client).complete("s", "u")

    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "response", [reply(None, "length"), reply("  \n"), SimpleNamespace(choices=[])]
)
def test_a_reply_without_text_is_an_error(config_path: Path, response: SimpleNamespace) -> None:
    with pytest.raises(LLMError):
        make_llm(config_path, FakeClient(response)).complete("s", "u")


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (reply("", "stop"), "empty reply"),
        (reply(None, "length"), "ran out"),
        (reply("Half an", "length"), "cut off"),
    ],
)
def test_an_empty_or_cut_off_reply_warns_and_is_not_returned(
    config_path: Path, caplog: pytest.LogCaptureFixture, response: SimpleNamespace, expected: str
) -> None:
    llm = make_llm(config_path, FakeClient(response))

    with caplog.at_level(logging.WARNING, logger="rag"), pytest.raises(LLMError):
        llm.complete("s", "u")

    assert expected in caplog.text.replace("returned an empty reply", "empty reply")


def test_a_cut_off_reply_never_becomes_an_answered_status(config_path: Path) -> None:
    config = load_config(config_path)
    retriever = SimpleNamespace(
        retrieve=lambda *a, **k: RetrievalResult([scored_chunk()], confidence=0.9)
    )
    llm = make_llm(config_path, FakeClient(reply("Half an", "length")))

    with pytest.raises(LLMError):
        answer("q", config, retriever, llm)


def test_missing_api_key_fails_only_when_called(config_path: Path) -> None:
    llm = LLM.from_config(load_config(config_path))

    with pytest.raises(ConfigError, match="GEMINI_KEY"):
        llm.complete("s", "u")


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [("content_filter", "safety or recitation filter"), ("tool_calls", "tool_calls")],
)
def test_a_reply_stopped_early_is_an_error(
    config_path: Path, caplog: pytest.LogCaptureFixture, finish_reason: str, expected: str
) -> None:
    llm = make_llm(config_path, FakeClient(reply("Half of a rec", finish_reason)))

    with caplog.at_level(logging.WARNING, logger="rag"), pytest.raises(LLMError, match=expected):
        llm.complete("s", "u")

    assert "stopped early" in caplog.text


def test_a_reply_without_a_finish_reason_is_accepted(config_path: Path) -> None:
    llm = make_llm(config_path, FakeClient(reply("An answer [1].", None)))

    assert llm.complete("s", "u") == "An answer [1]."


def test_from_config_passes_the_configured_timeout(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag import tracing

    created: dict = {}

    def fake_client(**kwargs):
        created.update(kwargs)
        return FakeClient(reply())

    monkeypatch.setattr(tracing, "get_llm_client", fake_client)
    monkeypatch.setenv("GEMINI_KEY", "test-key")
    config = load_config(config_path)

    LLM.from_config(config).complete("s", "u")

    assert (created["timeout"], created["max_retries"]) == (60.0, 0)


def test_last_attempts_counts_the_retry(config_path: Path) -> None:
    llm = make_llm(config_path, FakeClient(connection_error(), reply()))
    assert llm.last_attempts == 0
    llm.complete("rules", "question")
    assert llm.last_attempts == 2
