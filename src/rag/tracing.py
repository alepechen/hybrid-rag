"""Optional tracing with Langfuse (Task 6).

This is the only module that imports `langfuse`. Without Langfuse keys (or with
`tracing.enabled: false`) every function here does nothing, nothing is imported from
Langfuse, and nothing is sent. Call `configure(config)` once at startup; until then,
tracing is off.
"""

import contextlib
import contextvars
import functools
import hashlib
import json
import logging
import os
import subprocess
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import openai

from rag.config import API_BASE_URL, Config, ConfigError
from rag.models import ScoredChunk

logger = logging.getLogger(__name__)

TAGS = ("cli", "eval", "api")

F = TypeVar("F", bound=Callable[..., Any])


@dataclass
class _State:
    """Process-wide settings, set by `configure()` and `set_run()`. Off until configured."""

    enabled: bool = False
    chunk_text_chars: int = 0
    metadata: dict[str, str] = field(default_factory=dict)  # config hash and git commit
    tags: list[str] = field(default_factory=lambda: ["cli"])
    session_id: str | None = None
    trace_id: str | None = None  # of the latest trace, for `trace_url()`


_state = _State()
_question_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "question_id", default=None
)
# The trace of the current request. `_state.trace_id` is process-wide and so is wrong when
# the API serves requests in parallel threads.
_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_id", default=None)


def _client() -> Any:
    """The Langfuse client. Imported here so that nothing loads while tracing is off."""
    from langfuse import get_client

    return get_client()


def configure(config: Config) -> bool:
    """Decide from the config whether to trace, and prepare Langfuse if so. Returns the result.

    `auto` turns tracing on when both keys are set. `true` with a missing key is an error,
    because the user asked for traces that could not be sent.
    """
    env = config.langfuse_env
    has_keys = bool(env.get("LANGFUSE_PUBLIC_KEY") and env.get("LANGFUSE_SECRET_KEY"))
    setting = config.tracing.enabled
    if setting is True and not has_keys:
        raise ConfigError(
            "tracing.enabled is true, but LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is not set"
        )
    _state.enabled = has_keys if setting == "auto" else bool(setting)
    _state.chunk_text_chars = config.tracing.chunk_text_chars
    _state.metadata = {}
    if _state.enabled:
        # Langfuse reads its settings from the environment. `.env` is not exported by
        # `load_config`, so pass the values on without overriding what is already set.
        for name, value in env.items():
            os.environ.setdefault(name, value)
        _state.metadata = {"config_hash": config_hash(config), "git_commit": git_commit()}
    return _state.enabled


def set_run(tag: str, session_id: str | None = None) -> None:
    """Group this process's traces: tag them `cli`, `eval` or `api`, in one Langfuse session.

    An eval run passes its run ID as `session_id`, so the whole run can be browsed as a group.
    """
    if tag not in TAGS:
        raise ValueError(f"tag must be one of {TAGS}, not {tag!r}")
    _state.tags = [tag]
    _state.session_id = session_id


@contextlib.contextmanager
def question_context(question_id: str) -> Iterator[None]:
    """Mark the traces made inside this block with an eval question ID."""
    token = _question_id.set(question_id)
    try:
        yield
    finally:
        _question_id.reset(token)


def observe(name: str | None = None) -> Callable[[F], F]:
    """Decorator: run the function inside a Langfuse span when tracing is on.

    The choice is made at call time, so decorating at import time is safe. Inputs and
    outputs are not captured automatically, because they hold large objects (retrievers,
    clients). Call `record()` inside the function to attach the useful ones.
    """

    def decorate(func: F) -> F:
        traced: Callable[..., Any] | None = None
        span_name = name or func.__name__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal traced
            if not _state.enabled:
                return func(*args, **kwargs)
            if traced is None:
                from langfuse import observe as langfuse_observe

                traced = langfuse_observe(
                    name=span_name, capture_input=False, capture_output=False
                )(func)
            return traced(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def record(input: Any = None, output: Any = None, metadata: dict[str, Any] | None = None) -> None:
    """Attach input, output or metadata to the span that is currently running."""
    if not _state.enabled:
        return
    _client().update_current_span(input=input, output=output, metadata=metadata)


@contextlib.contextmanager
def trace_metadata() -> Iterator[None]:
    """Put the config hash, git commit, tags, session and question ID on the trace.

    Call it from inside a root span. It also remembers the trace ID for `trace_url()`.
    """
    if not _state.enabled:
        yield
        return
    from langfuse import propagate_attributes

    metadata = dict(_state.metadata)
    if (question_id := _question_id.get()) is not None:
        metadata["question_id"] = question_id
    _state.trace_id = _client().get_current_trace_id()
    _trace_id.set(_state.trace_id)
    with propagate_attributes(
        metadata=metadata, tags=list(_state.tags), session_id=_state.session_id
    ):
        yield


def current_trace_id() -> str | None:
    """The ID of the trace made by this thread's or task's latest traced call, if tracing is on."""
    return _trace_id.get() if _state.enabled else None


def trace_url() -> str | None:
    """The Langfuse URL of the most recent trace, or None if tracing is off or it can't be built."""
    if not _state.enabled or _state.trace_id is None:
        return None
    try:
        return _client().get_trace_url(trace_id=_state.trace_id)
    except Exception as error:  # noqa: BLE001 - a debug link must never break the command
        logger.warning("Could not build the trace URL: %s", error)
        return None


def get_llm_client(
    max_retries: int = 0,
    api_key: str | None = None,
    timeout: float = 60.0,
    base_url: str = API_BASE_URL,
) -> openai.OpenAI:
    """The chat client: Langfuse's drop-in `openai.OpenAI` when tracing is on, else the plain one.

    The drop-in records the model, messages, reply, token counts and latency of every call.
    `timeout` is in seconds; callers pass `generation.request_timeout`.
    """
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "base_url": base_url,
        "max_retries": max_retries,
        # The library's default is 10 minutes. A stalled call should fail and be retried.
        "timeout": timeout,
    }
    if _state.enabled:
        from langfuse.openai import OpenAI as TracedOpenAI

        return TracedOpenAI(**kwargs)
    return openai.OpenAI(**kwargs)


def flush() -> None:
    """Send any traces still waiting. Call before a short-lived process exits."""
    if not _state.enabled:
        return
    try:
        _client().flush()
    except Exception as error:  # noqa: BLE001 - must not hide the command's own result or error
        logger.warning("Could not flush traces: %s", error)


def chunk_summaries(chunks: Sequence[ScoredChunk]) -> list[dict[str, Any]]:
    """What to record about retrieved chunks: id, source, place, score, ranks and some text.

    The text is cut to `tracing.chunk_text_chars`; 0 leaves it out.
    """
    summaries = []
    for result in chunks:
        chunk = result.chunk
        summary: dict[str, Any] = {
            "id": chunk.id,
            "source": chunk.source,
            "section": chunk.section,
            "page": chunk.page,
            "score": result.score,
            "ranks": dict(result.ranks),
        }
        if _state.chunk_text_chars > 0:
            summary["text"] = chunk.text[: _state.chunk_text_chars]
        summaries.append(summary)
    return summaries


def config_hash(config: Config) -> str:
    """A short hash of the resolved settings, so traces from equal configs can be grouped."""
    payload = json.dumps(config.to_dict(), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def git_commit() -> str:
    """The short hash of HEAD, or `unknown` outside a git checkout."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else "unknown"
