"""Batched, cached embedding client."""

import hashlib
import logging
import re
import sqlite3
import time
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openai

from rag.config import API_BASE_URL, Config

logger = logging.getLogger(__name__)

CACHE_FILE = "embeddings.sqlite3"
MAX_RETRIES = 3
BACKOFF_SECONDS = 1.0  # doubles after each failed attempt: 1 s, 2 s, 4 s
MAX_SERVER_DELAY_SECONDS = 90.0  # never sleep longer than this on the server's advice
# Gemini's rate-limit errors say how long to wait, e.g. "Please retry in 59.5s."
_RETRY_HINT = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
# Errors that can succeed on a second try. Others, such as a bad API key, fail at once.
RETRYABLE_ERRORS = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)


def retry_delay(error: Exception, attempt: int) -> float:
    """Seconds to wait before retry number `attempt + 1`.

    This is the exponential backoff, or longer if the error asks for it. A per-minute
    rate limit can need far more than the backoff alone.
    """
    delay = BACKOFF_SECONDS * 2**attempt
    if hint := _RETRY_HINT.search(str(error)):
        # One extra second, so we don't arrive just before the limit resets.
        delay = max(delay, min(float(hint.group(1)) + 1, MAX_SERVER_DELAY_SECONDS))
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
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_dir / CACHE_FILE)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings "
            "(model TEXT, text_hash TEXT, vector BLOB, PRIMARY KEY (model, text_hash))"
        )

    @classmethod
    def from_config(cls, config: Config) -> "Embedder":
        def make_client() -> openai.OpenAI:
            # The library's own retries are off, so they don't multiply with ours.
            return openai.OpenAI(
                api_key=config.require_api_key(), base_url=API_BASE_URL, max_retries=0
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
        self._db.close()

    def embed(self, texts: Sequence[str]) -> EmbedResult:
        """Return a vector for each text, calling the API only for uncached texts.

        Each batch is cached as soon as it arrives, so if a later batch fails, a re-run
        does not pay for the earlier ones again.
        """
        keys = [text_key(text) for text in texts]
        vectors: dict[str, list[float]] = {}
        missing: dict[str, str] = {}  # key -> text, in first-seen order
        for key, text in zip(keys, texts, strict=True):
            if key in vectors or key in missing:
                continue
            cached = self._read(key)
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
            self._write(fresh)
            vectors.update(fresh)

        return EmbedResult([vectors[key] for key in keys], hits=hits, misses=len(missing))

    def _request(self, texts: list[str]) -> list[list[float]]:
        """Embed one batch, retrying temporary errors with exponential backoff."""
        if self._client is None:
            self._client = self._client_factory()
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = self._client.embeddings.create(model=self.model, input=texts)
                break
            except RETRYABLE_ERRORS as error:
                if attempt == MAX_RETRIES:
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
        # Gemini sends `None` instead of 0 as the first item's index.
        ordered = sorted(response.data, key=lambda item: item.index or 0)
        return [item.embedding for item in ordered]

    def _read(self, key: str) -> list[float] | None:
        row = self._db.execute(
            "SELECT vector FROM embeddings WHERE model = ? AND text_hash = ?", (self.model, key)
        ).fetchone()
        return None if row is None else array("d", row[0]).tolist()

    def _write(self, vectors: dict[str, list[float]]) -> None:
        with self._db:  # one transaction per batch
            self._db.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
                [(self.model, key, array("d", v).tobytes()) for key, v in vectors.items()],
            )
