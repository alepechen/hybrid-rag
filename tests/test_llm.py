import json
import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from fake_chat import FakeChat

from rag.config import ConfigError, load_config
from rag.generate.answer import answer
from rag.generate.llm import LLMError, complete, is_retryable, make_chat
from rag.models import Chunk, ScoredChunk
from rag.retrieve.pipeline import RetrievalResult


def chat_body(content: str | None = "An answer [1].", finish_reason: str | None = "stop") -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }


class Server:
    """A fake provider behind `httpx.MockTransport`: each request gets the next outcome."""

    def __init__(self, *outcomes: dict | httpx.Response | Exception) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[dict] = []
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, dict):
            return httpx.Response(200, json=outcome)
        return outcome


def rate_limited() -> httpx.Response:
    return httpx.Response(
        429, json={"error": {"message": "slow down"}}, headers={"retry-after": "0"}
    )


@pytest.fixture
def config(config_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_KEY", "test-key")
    return load_config(config_path)


def chat_for(config, server: Server):
    return make_chat(config, http_client=server.client)


def scored_chunk() -> ScoredChunk:
    return ScoredChunk(Chunk("id", "Body", "a.md", None, None, 0, "headers", "h"), 0.5, {})


def test_request_has_both_messages_and_the_configured_settings(config) -> None:
    server = Server(chat_body("  An answer [1].\n"))

    assert complete(chat_for(config, server), "rules", "question") == "An answer [1]."

    [body] = server.requests
    settings = config.generation
    assert body["messages"] == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "question"},
    ]
    assert (body["model"], body["temperature"]) == (settings.model, settings.temperature)
    assert body["reasoning_effort"] == "low"
    # `max_tokens` is sent as is: `max_completion_tokens` is not accepted by every provider.
    assert body["max_tokens"] == settings.max_tokens
    assert "max_completion_tokens" not in body


def test_omitted_reasoning_effort_is_not_sent(config) -> None:
    from dataclasses import replace

    settings = replace(config.generation, reasoning_effort="omit")
    server = Server(chat_body())

    complete(make_chat(config, settings, http_client=server.client), "s", "u")

    assert "reasoning_effort" not in server.requests[0]


def test_a_rate_limit_is_retried_once(config) -> None:
    server = Server(rate_limited(), chat_body())

    assert complete(chat_for(config, server), "s", "u") == "An answer [1]."
    assert len(server.requests) == 2


def test_a_rate_limit_that_persists_raises_the_openai_error(config) -> None:
    server = Server(rate_limited(), rate_limited(), chat_body())

    with pytest.raises(openai.RateLimitError) as caught:
        complete(chat_for(config, server), "s", "u")

    assert len(server.requests) == 2  # one try and one retry, no more
    assert is_retryable(caught.value)


def test_a_timeout_is_retried_once_then_raised(config) -> None:
    request = httpx.Request("POST", "https://test.invalid")
    server = Server(httpx.ReadTimeout("slow", request=request), httpx.ReadTimeout("slow"), {})

    with pytest.raises(openai.APITimeoutError) as caught:
        complete(chat_for(config, server), "s", "u")

    assert len(server.requests) == 2
    assert is_retryable(caught.value)


def test_a_permanent_error_is_not_retried(config) -> None:
    server = Server(httpx.Response(401, json={"error": {"message": "bad key"}}), chat_body())

    with pytest.raises(openai.AuthenticationError) as caught:
        complete(chat_for(config, server), "s", "u")

    assert len(server.requests) == 1
    assert not is_retryable(caught.value)


@pytest.mark.parametrize(
    ("content", "finish_reason"), [(None, "length"), (None, "stop"), ("  \n", "stop")]
)
def test_a_reply_without_text_is_an_error(config, content, finish_reason) -> None:
    server = Server(chat_body(content, finish_reason))

    with pytest.raises(LLMError):
        complete(chat_for(config, server), "s", "u")


@pytest.mark.parametrize(
    ("content", "finish_reason", "expected"),
    [
        (None, "stop", "empty reply"),
        (None, "length", "ran out"),
        ("Half an", "length", "cut off"),
        ("Half of a rec", "content_filter", "stopped early"),
        ("Half of a rec", "tool_calls", "stopped early"),
    ],
)
def test_an_empty_or_cut_off_reply_warns_and_is_not_returned(
    config, caplog: pytest.LogCaptureFixture, content, finish_reason, expected
) -> None:
    server = Server(chat_body(content, finish_reason))

    with caplog.at_level(logging.WARNING, logger="rag"), pytest.raises(LLMError):
        complete(chat_for(config, server), "s", "u")

    assert expected in caplog.text.replace("returned an empty reply", "empty reply")


def test_a_content_filter_stop_names_the_filter(config) -> None:
    server = Server(chat_body("Half", "content_filter"))

    with pytest.raises(LLMError, match="safety or recitation filter"):
        complete(chat_for(config, server), "s", "u")


def test_a_cut_off_reply_never_becomes_an_answered_status(config) -> None:
    retriever = SimpleNamespace(
        retrieve=lambda *a, **k: RetrievalResult([scored_chunk()], confidence=0.9)
    )
    server = Server(chat_body("Half an", "length"))

    with pytest.raises(LLMError):
        answer("q", config, retriever, chat_for(config, server))


def test_a_reply_without_a_finish_reason_is_accepted() -> None:
    assert complete(FakeChat("An answer [1]."), "s", "u") == "An answer [1]."


def test_missing_api_key_fails_only_when_called(config_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_KEY", raising=False)
    chat = make_chat(load_config(config_path))  # building it needs no key

    with pytest.raises(ConfigError, match="GEMINI_KEY"):
        complete(chat, "s", "u")


def test_the_client_uses_the_configured_timeout_and_one_retry(config) -> None:
    chat = make_chat(config)

    assert chat.request_timeout == config.generation.request_timeout
    assert chat.max_retries == 1
