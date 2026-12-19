"""Batched, cached embedding client."""

import hashlib
import logging
import re
import sqlite3
import threading
import time
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import openai

from rag.config import API_BASE_URL, Config

logger = logging.getLogger(__name__)

CACHE_FILE = "embeddings.sqlite3"
# How long a write waits for another process (e.g. a parallel ingest) to release the cache.
CACHE_LOCK_TIMEOUT_SECONDS = 30.0
MAX_RETRIES = 3
BACKOFF_SECONDS = 1.0  # doubles after each failed attempt: 1 s, 2 s, 4 s
MAX_SERVER_DELAY_SECONDS = 90.0  # never sleep longer than this on the server's advice
# Gemini's rate-limit errors say how long to wait, e.g. "Please retry in 59.5s."
_RETRY_HINT = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
# HTTP statuses that can succeed on a second try, as well as every 5xx: request timeout,
# conflict and rate limit. Others, such as 401 for a bad API key, fail at once.
RETRYABLE_STATUSES = frozenset({408, 409, 429})


class EmbeddingError(openai.OpenAIError):
    """The API answered, but not with one usable vector per text."""


def is_retryable(error: Exception) -> bool:
    """Whether a failed API call can succeed if it is sent again."""
    if isinstance(error, openai.APIConnectionError):  # includes timeouts
        return True
    return isinstance(error, openai.APIStatusError) and (
        error.status_code in RETRYABLE_STATUSES or error.status_code >= 500
    )


def _parse_retry_after(value: str) -> float | None:
    """Seconds from a `Retry-After` value: a number of seconds, or an HTTP date."""
    try:
        return float(value)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:  # a date without a zone is UTC
        when = when.replace(tzinfo=UTC)
    return (when - datetime.now(UTC)).total_seconds()


def _server_delay(error: Exception) -> float | None:
    """Seconds the server asked us to wait, from `Retry-After` or Gemini's message text."""
    if isinstance(error, openai.APIStatusError):
        header = error.response.headers.get("retry-after", "").strip()
        if header and (seconds := _parse_retry_after(header)) is not None:
            return seconds
    if hint := _RETRY_HINT.search(str(error)):
        return float(hint.group(1))
    return None


def retry_delay(error: Exception, attempt: int) -> float:
    """Seconds to wait before retry number `attempt + 1`.

    This is the exponential backoff, or longer if the server asks for it. A per-minute
    rate limit can need far more than the backoff alone.
    """
    delay = BACKOFF_SECONDS * 2**attempt
    if (server := _server_delay(error)) is not None:
        # One extra second, so we don't arrive just before the limit resets.
        delay = max(delay, min(server + 1, MAX_SERVER_DELAY_SECONDS))
    return delay


@dataclass
class EmbedResult:
    """One vector per input text, in input order.

    `hits` and `misses` count distinct texts: those found in the cache and those sent
    to the API. A text that appears twice in one call is counted once.
    """

    vectors: list[list[float]]
    hits: int
    misses: int


def text_key(text: str) -> str:
    """The cache key for a text. Unlike `content_hash`, any change gives a new key."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Embedder:
    """Embeds texts through the Gemini API, with an SQLite cache keyed by `(model, text)`.

    The API client is only created on the first cache miss, so a fully cached run needs
    no API key. Use as a context manager, or call `close()`.

    One instance can be shared between threads (e.g. by a web server): cache access is
    serialized by a lock, and API calls run outside it.
    """

    def __init__(
        self,
        model: str,
        batch_size: int,
        cache_dir: Path,
        client_factory: Callable[[], Any],
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model = model
        self.batch_size = batch_size
        self._client_factory = client_factory
        self._client: Any = None
        self._sleep = sleep
        self._lock = threading.Lock()
        cache_dir.mkdir(parents=True, exist_ok=True)
        # The lock above makes sharing the connection between threads safe.
        self._db = sqlite3.connect(
            cache_dir / CACHE_FILE, timeout=CACHE_LOCK_TIMEOUT_SECONDS, check_same_thread=False
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings "
            "(model TEXT, text_hash TEXT, vector BLOB, PRIMARY KEY (model, text_hash))"
        )

    @classmethod
    def from_config(cls, config: Config) -> "Embedder":
        def make_client() -> openai.OpenAI:
            # The library's own retries are off, so they don't multiply with ours. Without a
            # timeout of our own, a stalled connection would wait 10 minutes per attempt.
            return openai.OpenAI(
                api_key=config.require_api_key(),
                base_url=API_BASE_URL,
                max_retries=0,
                timeout=config.embedding.request_timeout,
            )

        return cls(
            model=config.embedding.model,
            batch_size=config.embedding.batch_size,
            cache_dir=config.paths.cache_dir,
            client_factory=make_client,
        )

    def __enter__(self) -> "Embedder":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def embed(self, texts: Sequence[str], cache: bool = True) -> EmbedResult:
        """Return a vector for each text, calling the API only for uncached texts.

        Each batch is cached as soon as it arrives, so if a later batch fails, a re-run
        does not pay for the earlier ones again. With `cache=False` the cache is neither
        read nor written, so the texts are never stored on disk.
        """
        keys = [text_key(text) for text in texts]
        vectors: dict[str, list[float]] = {}
        missing: dict[str, str] = {}  # key -> text, in first-seen order
        for key, text in zip(keys, texts, strict=True):
            if key in vectors or key in missing:
                continue
            cached = self._read(key) if cache else None
            if cached is None:
                missing[key] = text
            else:
                vectors[key] = cached
        hits = len(vectors)

        pending = list(missing.items())
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start : start + self.batch_size]
            embedded = self._request([text for _, text in batch])
            fresh = {key: vector for (key, _), vector in zip(batch, embedded, strict=True)}
            if cache:
                self._write(fresh)
            vectors.update(fresh)

        return EmbedResult([vectors[key] for key in keys], hits=hits, misses=len(missing))

    def _request(self, texts: list[str]) -> list[list[float]]:
        """Embed one batch, retrying temporary errors with exponential backoff."""
        with self._lock:
            if self._client is None:
                self._client = self._client_factory()
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = self._client.embeddings.create(model=self.model, input=texts)
                break
            except openai.OpenAIError as error:
                if not is_retryable(error) or attempt == MAX_RETRIES:
                    raise
                delay = retry_delay(error, attempt)
                logger.warning(
                    "Embedding request failed (%s). Retry %d of %d in %.0f s",
                    error,
                    attempt + 1,
                    MAX_RETRIES,
                    delay,
                )
                self._sleep(delay)
        return _vectors(response, len(texts))

    def _read(self, key: str) -> list[float] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT vector FROM embeddings WHERE model = ? AND text_hash = ?",
                (self.model, key),
            ).fetchone()
        return None if row is None else array("d", row[0]).tolist()

    def _write(self, vectors: dict[str, list[float]]) -> None:
        rows = [(self.model, key, array("d", v).tobytes()) for key, v in vectors.items()]
        with self._lock, self._db:  # one transaction per batch
            self._db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)", rows)


def _vectors(response: Any, expected: int) -> list[list[float]]:
    """The response's vectors in input order. Anything unusable raises `EmbeddingError`,
    so a bad reply is never cached."""
    data = response.data or []
    if len(data) != expected:
        raise EmbeddingError(f"asked for {expected} embeddings, the API returned {len(data)}")
    # Gemini sends `None` instead of 0 as the first item's index.
    vectors = [item.embedding for item in sorted(data, key=lambda item: item.index or 0)]
    if not all(vectors) or len({len(vector) for vector in vectors}) != 1:
        raise EmbeddingError("the API returned an empty embedding, or ones of different lengths")
    return vectors
