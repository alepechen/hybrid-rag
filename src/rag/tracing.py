"""Optional tracing with Langfuse.

This is the only module that imports `langfuse`. Without Langfuse keys (or with
`tracing.enabled: false`) every function here does nothing, nothing is imported from
Langfuse, and nothing is sent. Call `configure(config)` once at startup; until then,
tracing is off.

One request is one trace: the caller opens a root span with `request()`, retrieval adds a
child `span()`, and every model call gets its own `CallbackHandler` from `callbacks()`,
which attaches to the span that is open. A Langfuse failure is logged and never raised.
"""

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.config import Config, ConfigError
from rag.models import ScoredChunk

logger = logging.getLogger(__name__)

TAGS = ("cli", "eval", "api")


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


def _client() -> Any:
    """The Langfuse client. Imported here so that nothing loads while tracing is off."""
    from langfuse import get_client

    return get_client()


# LangChain sends prompts and document text to LangSmith when any of these is set to true.
_LANGSMITH_VARS = (
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
)


def _disable_langsmith() -> None:
    """Turn LangSmith off, whatever the environment says. Call before any model call."""
    for name in _LANGSMITH_VARS:
        os.environ[name] = "false"


def configure(config: Config) -> bool:
    """Decide from the config whether to trace, and prepare Langfuse if so. Returns the result.

    `auto` turns tracing on when both keys are set. `true` with a missing key is an error,
    because the user asked for traces that could not be sent.
    """
    _disable_langsmith()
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


class Run:
    """The root span of one request. Does nothing when tracing is off or Langfuse failed."""

    def __init__(self, span: Any = None, trace_id: str | None = None) -> None:
        self._span = span
        self.trace_id = trace_id

    def update(self, **fields: Any) -> None:
        """Set `input`, `output` or `metadata` on the span."""
        if self._span is None:
            return
        try:
            self._span.update(**fields)
        except Exception as error:  # noqa: BLE001 - tracing must never break a request
            logger.warning("Could not update the trace: %s", error)


_run: contextvars.ContextVar[Run | None] = contextvars.ContextVar("run", default=None)


@contextlib.contextmanager
def request(name: str, input: Any = None) -> Iterator[Run]:
    """Open the root span of one request: the config hash, git commit, tags, session and
    question ID go on the trace. Model calls and spans made inside belong to this trace.

    The trace ID is `run.trace_id`, which stays right when requests run in parallel.
    """
    if not _state.enabled:
        yield Run()
        return
    stack = contextlib.ExitStack()
    run = Run()
    try:
        from langfuse import propagate_attributes

        metadata = dict(_state.metadata)
        if (question_id := _question_id.get()) is not None:
            metadata["question_id"] = question_id
        span = stack.enter_context(
            _client().start_as_current_observation(name=name, as_type="span", input=input)
        )
        stack.enter_context(
            propagate_attributes(
                metadata=metadata, tags=list(_state.tags), session_id=_state.session_id
            )
        )
        run = Run(span, getattr(span, "trace_id", None))
        _state.trace_id = run.trace_id
    except Exception as error:  # noqa: BLE001 - a Langfuse outage must not fail the request
        logger.warning("Tracing is unavailable: %s", error)
        _close(stack)
        stack = contextlib.ExitStack()
    token = _run.set(run)
    try:
        yield run
    finally:
        _run.reset(token)
        _close(stack)


def _close(stack: contextlib.ExitStack) -> None:
    try:
        stack.close()
    except Exception as error:  # noqa: BLE001
        logger.warning("Could not finish the trace: %s", error)


@contextlib.contextmanager
def span(name: str, input: Any = None) -> Iterator[Run]:
    """A child span of the current request, e.g. retrieval. Without a request, its own trace."""
    if not _state.enabled:
        yield Run()
        return
    stack = contextlib.ExitStack()
    run = Run()
    try:
        observation = stack.enter_context(
            _client().start_as_current_observation(name=name, as_type="span", input=input)
        )
        run = Run(observation, getattr(observation, "trace_id", None))
        _state.trace_id = run.trace_id  # for `trace_url()`
    except Exception as error:  # noqa: BLE001
        logger.warning("Tracing is unavailable: %s", error)
        _close(stack)
        stack = contextlib.ExitStack()
    try:
        yield run
    finally:
        _close(stack)


def set_output(output: Any) -> None:
    """Set the output of the current request's root span, if there is one."""
    if run := _run.get():
        run.update(output=output)


def callbacks() -> list[Any]:
    """LangChain callbacks for one model call: a new Langfuse handler each time, or none.

    The handler joins the trace of the span that is open. It is never shared between
    calls, because its `last_trace_id` holds only the latest one.
    """
    if not _state.enabled:
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception as error:  # noqa: BLE001
        logger.warning("Could not set up tracing for the model call: %s", error)
        return []


def trace_url() -> str | None:
    """The Langfuse URL of the most recent trace, or None if tracing is off or it can't be built."""
    if not _state.enabled or _state.trace_id is None:
        return None
    try:
        return _client().get_trace_url(trace_id=_state.trace_id)
    except Exception as error:  # noqa: BLE001 - a debug link must never break the command
        logger.warning("Could not build the trace URL: %s", error)
        return None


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
