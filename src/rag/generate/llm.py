"""Gemini chat completion call (Task 3)."""

import logging
import time
from collections.abc import Callable
from typing import Any

from rag import tracing
from rag.config import Config, GenerationConfig
from rag.ingest.embed import RETRYABLE_ERRORS, retry_delay

logger = logging.getLogger(__name__)

MAX_RETRIES = 3


class LLMError(Exception):
    """The API call succeeded, but the reply has no text or was cut off."""


class LLM:
    """Sends one system prompt and one user message to the chat model.

    The API client is only created on the first call, so a question that the confidence
    gate refuses needs no client.
    """

    def __init__(
        self,
        settings: GenerationConfig,
        client_factory: Callable[[], Any],
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._client_factory = client_factory
        self._client: Any = None
        self._sleep = sleep

    @classmethod
    def from_config(cls, config: Config) -> "LLM":
        def make_client() -> Any:
            # The library's own retries are off, so that there is exactly one retry.
            return tracing.get_llm_client(max_retries=0, api_key=config.require_api_key())

        return cls(config.generation, client_factory=make_client)

    def complete(self, system: str, user: str) -> str:
        """Return the model's reply, without surrounding whitespace.

        A temporary error (connection, rate limit or server) is retried up to 3 times. Others,
        such as a bad API key, fail at once, because a retry cannot fix them.
        """
        if self._client is None:
            self._client = self._client_factory()
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.settings.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=self.settings.temperature,
                    max_tokens=self.settings.max_tokens,
                    reasoning_effort=self.settings.reasoning_effort,
                )
                break
            except RETRYABLE_ERRORS as error:
                if attempt == MAX_RETRIES:
                    raise
                delay = retry_delay(error, attempt)
                logger.warning("LLM request failed (%s). Retrying in %.0f s", error, delay)
                self._sleep(delay)
        return _reply_text(response)


def _reply_text(response: Any) -> str:
    """The first choice's text. An empty or cut-off reply is an error, never an answer."""
    if not response.choices:
        raise LLMError("the model returned no choices")
    choice = response.choices[0]
    text = (choice.message.content or "").strip()
    if choice.finish_reason == "length":
        message = "the reply was cut off at generation.max_tokens"
        if not text:
            message = "the reply is empty: generation.max_tokens ran out before any text"
        logger.warning("%s. Raise max_tokens or lower reasoning_effort", message)
        raise LLMError(message)
    if not text:
        logger.warning("The model returned an empty reply")
        raise LLMError(f"the model returned no text (finish reason: {choice.finish_reason})")
    return text
