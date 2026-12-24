"""Batched, cached embedding client."""

import hashlib
import logging
import sqlite3
import threading
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import openai
from langchain_core.embeddings import Embeddings

from rag.config import API_BASE_URL, Config

logger = logging.getLogger(__name__)

CACHE_FILE = "embeddings.sqlite3"
# How long a write waits for another process (e.g. a parallel ingest) to release the cache.
CACHE_LOCK_TIMEOUT_SECONDS = 30.0
# The SDK waits 0.5 s, doubling up to 8 s, or as the server's `Retry-After` says. Three
# retries wait about 3.5 s in all, too short for a per-minute quota, so there are more.
MAX_RETRIES = 6


class EmbeddingError(openai.OpenAIError):
    """The API answered, but not with one usable vector per text."""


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


def make_remote(config: Config, http_client: httpx.Client | None = None) -> Embeddings:
    """The `OpenAIEmbeddings` client for Gemini's endpoint. `http_client` is for tests.

    The API key is read when the first request is sent.
    """
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=config.embedding.model,
        base_url=API_BASE_URL,
        api_key=lambda: config.require_api_key(),
        # Gemini takes text, not token lists, and the default would count tokens.
        check_embedding_ctx_length=False,
        # The default sends 250 texts in one request.
        chunk_size=config.embedding.batch_size,
        max_retries=MAX_RETRIES,
        timeout=config.embedding.request_timeout,
        http_client=http_client,
    )


class Embedder(Embeddings):
    """LangChain `Embeddings` with an SQLite cache keyed by `(model, text)` in front.

    Texts the cache lacks go to `remote`, an `Embeddings` object (`OpenAIEmbeddings` for
    Gemini's OpenAI-compatible endpoint), which does the batching and the retries. The
    remote is only created on the first cache miss, so a fully cached run needs no API key.
    Use as a context manager, or call `close()`.

    `embed_documents` and `embed_query` make this usable wherever LangChain wants an
    `Embeddings` (the semantic chunker). `hits` and `misses` add up the texts they served
    from the cache and sent out. `embed` is the same lookup with the counts of one call.

    One instance can be shared between threads (e.g. by a web server): cache access is
    serialized by a lock, and API calls run outside it.
    """

    def __init__(
        self,
        model: str,
        batch_size: int,
        cache_dir: Path,
        remote_factory: Callable[[], Embeddings],
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model = model
        self.batch_size = batch_size
        self.hits = 0
        self.misses = 0
        self._remote_factory = remote_factory
        self._remote: Embeddings | None = None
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
        return cls(
            model=config.embedding.model,
            batch_size=config.embedding.batch_size,
            cache_dir=config.paths.cache_dir,
            remote_factory=lambda: make_remote(config),
        )

    def __enter__(self) -> "Embedder":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        result = self.embed(texts)
        with self._lock:
            self.hits += result.hits
            self.misses += result.misses
        return result.vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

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
        """Embed one batch. The remote retries temporary errors itself."""
        with self._lock:
            if self._remote is None:
                self._remote = self._remote_factory()
            remote = self._remote
        return _checked(remote.embed_documents(texts), len(texts))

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


def _checked(vectors: list[list[float]], expected: int) -> list[list[float]]:
    """The vectors if there is one usable vector per text. Anything else raises
    `EmbeddingError`, so a bad reply is never cached."""
    if len(vectors) != expected:
        raise EmbeddingError(f"asked for {expected} embeddings, the API returned {len(vectors)}")
    if not all(vectors) or len({len(vector) for vector in vectors}) != 1:
        raise EmbeddingError("the API returned an empty embedding, or ones of different lengths")
    return vectors
