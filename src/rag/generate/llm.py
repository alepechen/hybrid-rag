"""Gemini chat completion call (Task 3)."""

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import openai

from rag import tracing
from rag.config import Config, GenerationConfig
from rag.ingest.embed import is_retryable, retry_delay

logger = logging.getLogger(__name__)

MAX_RETRIES = 1  # the plan asks for a single retry


class LLMError(Exception):
    """The API call succeeded, but the reply has no text or was cut off."""


# Finish reasons that mean the model ended its reply itself. Gemini's OpenAI-compatible
# endpoint reports a safety or recitation stop as "content_filter", often after part of
# the reply; `None` is accepted because some responses leave the field out.
COMPLETE_FINISH_REASONS = frozenset({"stop", None})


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
        self._client_lock = threading.Lock()
        self._sleep = sleep
        # Per thread, so that parallel requests (the API) each see their own call's count.
        self._local = threading.local()

    @property
    def last_attempts(self) -> int:
        """How many requests this thread's latest `complete` call sent (0 before any)."""
        return getattr(self._local, "attempts", 0)

    @classmethod
    def from_config(cls, config: Config) -> "LLM":
        def make_client() -> Any:
            # The library's own retries are off, so that ours are the only ones.
            return tracing.get_llm_client(
                max_retries=0,
                api_key=config.require_api_key(),
                timeout=config.generation.request_timeout,
            )

        return cls(config.generation, client_factory=make_client)

    def complete(self, system: str, user: str) -> str:
        """Return the model's reply, without surrounding whitespace.

        A temporary error (connection, timeout, rate limit or server) is retried once.
        Others, such as a bad API key, fail at once, because a retry cannot fix them.
        """
        with self._client_lock:
            if self._client is None:
                self._client = self._client_factory()
        for attempt in range(MAX_RETRIES + 1):
            self._local.attempts = attempt + 1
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
            except openai.OpenAIError as error:
                if not is_retryable(error) or attempt == MAX_RETRIES:
                    raise
                delay = retry_delay(error, attempt)
                logger.warning("LLM request failed (%s). Retrying in %.0f s", error, delay)
                self._sleep(delay)
        return _reply_text(response)


def _reply_text(response: Any) -> str:
    """The first choice's text. An empty or cut-off reply is an error, never an answer.

    Cut off means stopped by the token limit, by a content filter, or for any other
    reason than the model finishing its reply.
    """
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
    if choice.finish_reason not in COMPLETE_FINISH_REASONS:
        message = f"the reply was stopped early (finish reason: {choice.finish_reason})"
        if choice.finish_reason == "content_filter":
            message += ", by the provider's safety or recitation filter"
        logger.warning("%s", message)
        raise LLMError(message)
    if not text:
        logger.warning("The model returned an empty reply")
        raise LLMError(f"the model returned no text (finish reason: {choice.finish_reason})")
    return text
