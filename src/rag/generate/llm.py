"""The chat model: a `ChatOpenAI` client for any OpenAI-compatible provider, and reply checks."""

import logging
from typing import TYPE_CHECKING, Any

import httpx
import openai
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from rag import tracing
from rag.config import Config, GenerationConfig

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# The SDK retries a temporary error this many times, waiting as the server's `Retry-After`
# asks. `timeout` applies to each attempt, so the worst case is about
# (MAX_RETRIES + 1) * timeout plus the waits (the SDK honours `Retry-After` up to 2 minutes).
MAX_RETRIES = 1

# HTTP statuses that can succeed on a second try, as well as every 5xx: request timeout,
# conflict and rate limit. Others, such as 401 for a bad API key, fail at once.
RETRYABLE_STATUSES = frozenset({408, 409, 429})

# Finish reasons that mean the model ended its reply itself. Gemini's OpenAI-compatible
# endpoint reports a safety or recitation stop as "content_filter", often after part of
# the reply; `None` is accepted because some responses leave the field out.
COMPLETE_FINISH_REASONS = frozenset({"stop", None})


class LLMError(Exception):
    """The API call succeeded, but the reply has no text or was cut off."""


def is_retryable(error: Exception) -> bool:
    """Whether a failed API call can succeed if it is sent again."""
    if isinstance(error, openai.APIConnectionError):  # includes timeouts
        return True
    return isinstance(error, openai.APIStatusError) and (
        error.status_code in RETRYABLE_STATUSES or error.status_code >= 500
    )


def make_chat(
    config: Config,
    settings: GenerationConfig | None = None,
    http_client: httpx.Client | None = None,
) -> "ChatOpenAI":
    """A chat client for `settings` (default: `config.generation`).

    The API key is read when the first request is sent, so a question that the confidence
    gate refuses needs no key. `max_tokens` goes in `extra_body`: `ChatOpenAI` would rename
    it `max_completion_tokens`, which not every provider accepts. `http_client` is for tests.
    """
    from langchain_openai import ChatOpenAI

    settings = settings or config.generation
    extra: dict[str, Any] = {}
    if settings.reasoning_effort != "omit":
        extra["reasoning_effort"] = settings.reasoning_effort
    return ChatOpenAI(
        model=settings.model,
        base_url=settings.base_url,
        api_key=lambda: config.require_api_key(settings.api_key_env),
        temperature=settings.temperature,
        timeout=settings.request_timeout,
        max_retries=MAX_RETRIES,
        extra_body={"max_tokens": settings.max_tokens},
        http_client=http_client,
        **extra,
    )


def complete(chat: Any, system: str, user: str) -> str:
    """Send one system prompt and one user message; return the reply without surrounding space."""
    # A new Langfuse handler for each call, so no handler is ever shared between requests.
    messages = [SystemMessage(system), HumanMessage(user)]
    return reply_text(chat.invoke(messages, config={"callbacks": tracing.callbacks()}))


def reply_text(message: BaseMessage) -> str:
    """The reply's text. An empty or cut-off reply is an error, never an answer.

    Cut off means stopped by the token limit, by a content filter, or for any other
    reason than the model finishing its reply.
    """
    text = (message.text or "").strip()
    finish_reason = message.response_metadata.get("finish_reason")
    if finish_reason == "length":
        problem = "the reply was cut off at generation.max_tokens"
        if not text:
            problem = "the reply is empty: generation.max_tokens ran out before any text"
        logger.warning("%s. Raise max_tokens or lower reasoning_effort", problem)
        raise LLMError(problem)
    if finish_reason not in COMPLETE_FINISH_REASONS:
        problem = f"the reply was stopped early (finish reason: {finish_reason})"
        if finish_reason == "content_filter":
            problem += ", by the provider's safety or recitation filter"
        logger.warning("%s", problem)
        raise LLMError(problem)
    if not text:  # a null reply arrives as ""
        logger.warning("The model returned an empty reply")
        raise LLMError(f"the model returned no text (finish reason: {finish_reason})")
    return text
