import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from rag.config import ConfigError, load_config
from rag.generate.llm import LLM, LLMError


def reply(content: str | None = "An answer [1].", finish_reason: str = "stop") -> SimpleNamespace:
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
        }
    ]


def test_a_temporary_error_is_retried_once(config_path: Path) -> None:
    client = FakeClient(connection_error(), reply())
    delays: list[float] = []

    assert make_llm(config_path, client, delays).complete("s", "u") == "An answer [1]."
    assert (len(client.calls), delays) == (2, [1.0])


def test_a_second_failure_is_raised(config_path: Path) -> None:
    client = FakeClient(connection_error(), connection_error(), reply())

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


def test_a_cut_off_reply_is_returned_with_a_warning(
    config_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    llm = make_llm(config_path, FakeClient(reply("Half an", "length")))

    with caplog.at_level(logging.WARNING, logger="rag"):
        assert llm.complete("s", "u") == "Half an"

    assert "cut off" in caplog.text


def test_missing_api_key_fails_only_when_called(config_path: Path) -> None:
    llm = LLM.from_config(load_config(config_path))

    with pytest.raises(ConfigError, match="GEMINI_KEY"):
        llm.complete("s", "u")
