from pathlib import Path

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from rag.api import app as app_module
from rag.config import load_config


def status_error(status: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://test.invalid")
    response = httpx.Response(status, request=request)
    return openai.APIStatusError("boom", response=response, body=None)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (
            openai.RateLimitError(
                "slow",
                response=httpx.Response(429, request=httpx.Request("POST", "https://t.invalid")),
                body=None,
            ),
            503,
        ),
        (openai.APITimeoutError(request=httpx.Request("POST", "https://t.invalid")), 504),
        (openai.APIConnectionError(request=httpx.Request("POST", "https://t.invalid")), 502),
        (status_error(500), 502),
    ],
)
def test_ask_maps_provider_errors(
    config_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, status: int
) -> None:
    def failing_answer(*args, **kwargs):
        raise error

    monkeypatch.setattr(app_module, "answer", failing_answer)
    with TestClient(app_module.create_app(load_config(config_path))) as client:
        response = client.post("/v1/ask", json={"question": "q?"})

    assert response.status_code == status
