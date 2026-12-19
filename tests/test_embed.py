from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from rag.config import ConfigError, load_config
from rag.ingest.embed import Embedder, EmbeddingError, is_retryable, retry_delay, text_key


def vector_for(text: str) -> list[float]:
    return [float(len(text)), sum(map(ord, text)) / 7]


class FakeClient:
    """Stands in for the `openai.OpenAI` client. Raises the queued errors before succeeding."""

    def __init__(
        self, errors: list[Exception | None] | None = None, first_index: int | None = 0
    ) -> None:
        self.first_index = first_index
        self.errors = list(errors or [])
        self.calls: list[tuple[str, list[str]]] = []
        self.embeddings = self

    def create(self, model: str, input: list[str]) -> SimpleNamespace:
        self.calls.append((model, list(input)))
        if self.errors and (error := self.errors.pop(0)):
            raise error
        data = [
            SimpleNamespace(index=i or self.first_index, embedding=vector_for(t))
            for i, t in enumerate(input)
        ]
        return SimpleNamespace(data=data[::-1])  # out of order, to check we sort by index


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=httpx.Request("POST", "https://test.invalid"))


def auth_error() -> openai.AuthenticationError:
    request = httpx.Request("POST", "https://test.invalid")
    return openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=request), body=None
    )


def make_embedder(
    cache_dir: Path,
    client: FakeClient,
    model: str = "model-a",
    batch_size: int = 2,
    delays: list[float] | None = None,
) -> Embedder:
    sleep = (delays if delays is not None else []).append
    return Embedder(model, batch_size, cache_dir, lambda: client, sleep=sleep)


def test_sends_batches_and_keeps_input_order(tmp_path: Path) -> None:
    client = FakeClient()
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]

    with make_embedder(tmp_path, client) as embedder:
        result = embedder.embed(texts)

    assert [batch for _, batch in client.calls] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert result.vectors == [vector_for(text) for text in texts]
    assert (result.hits, result.misses) == (0, 5)


def test_missing_first_index_is_read_as_zero(tmp_path: Path) -> None:
    texts = ["a", "bb", "ccc"]
    with make_embedder(tmp_path, FakeClient(first_index=None), batch_size=3) as embedder:
        assert embedder.embed(texts).vectors == [vector_for(text) for text in texts]


def test_second_run_is_served_from_the_cache(tmp_path: Path) -> None:
    with make_embedder(tmp_path / "cache", FakeClient()) as embedder:
        first = embedder.embed(["a", "bb", "ccc"])

    def no_client() -> None:
        raise AssertionError("a cached run must not create a client")

    with Embedder("model-a", 2, tmp_path / "cache", no_client) as embedder:
        second = embedder.embed(["a", "bb", "ccc"])

    assert second.vectors == first.vectors
    assert (second.hits, second.misses) == (3, 0)


def test_only_new_text_is_sent(tmp_path: Path) -> None:
    client = FakeClient()
    with make_embedder(tmp_path, client) as embedder:
        embedder.embed(["a", "bb"])
        result = embedder.embed(["bb", "new", "a", "A "])

    assert client.calls[-1][1] == ["new", "A "]  # keys are exact: case and spaces matter
    assert result.vectors == [vector_for(t) for t in ["bb", "new", "a", "A "]]
    assert (result.hits, result.misses) == (2, 2)


def test_repeated_text_is_sent_once(tmp_path: Path) -> None:
    client = FakeClient()
    with make_embedder(tmp_path, client) as embedder:
        result = embedder.embed(["a", "a", "a"])

    assert client.calls == [("model-a", ["a"])]
    assert result.vectors == [vector_for("a")] * 3
    assert (result.hits, result.misses) == (0, 1)


def test_cache_is_separate_for_each_model(tmp_path: Path) -> None:
    client = FakeClient()
    with make_embedder(tmp_path, client, model="model-a") as embedder:
        embedder.embed(["a"])
    with make_embedder(tmp_path, client, model="model-b") as embedder:
        result = embedder.embed(["a"])

    assert result.misses == 1
    assert [model for model, _ in client.calls] == ["model-a", "model-b"]


def test_empty_input_makes_no_calls(tmp_path: Path) -> None:
    client = FakeClient()
    with make_embedder(tmp_path, client) as embedder:
        result = embedder.embed([])

    assert (result.vectors, result.hits, result.misses) == ([], 0, 0)
    assert client.calls == []


def test_retries_with_exponential_backoff(tmp_path: Path) -> None:
    client = FakeClient([connection_error() for _ in range(3)])
    delays: list[float] = []

    with make_embedder(tmp_path, client, delays=delays) as embedder:
        result = embedder.embed(["a"])

    assert result.vectors == [vector_for("a")]
    assert delays == [1.0, 2.0, 4.0]
    assert len(client.calls) == 4


@pytest.mark.parametrize(
    ("message", "attempt", "delay"),
    [
        ("Please retry in 59.5s.", 0, 60.5),
        ("Please retry in 0.2s.", 2, 4.0),  # never shorter than the backoff
        ("Please retry in 7200s.", 0, 90.0),  # never longer than the cap
        ("no hint here", 1, 2.0),
    ],
)
def test_retry_delay_follows_the_server_hint(message: str, attempt: int, delay: float) -> None:
    assert retry_delay(RuntimeError(message), attempt) == delay


def test_gives_up_after_three_retries(tmp_path: Path) -> None:
    client = FakeClient([connection_error() for _ in range(4)])

    with make_embedder(tmp_path, client) as embedder, pytest.raises(openai.APIConnectionError):
        embedder.embed(["a"])

    assert len(client.calls) == 4


def test_permanent_error_is_not_retried(tmp_path: Path) -> None:
    client = FakeClient([auth_error()])
    delays: list[float] = []

    with make_embedder(tmp_path, client, delays=delays) as embedder:
        with pytest.raises(openai.AuthenticationError):
            embedder.embed(["a"])

    assert (len(client.calls), delays) == (1, [])


def test_finished_batches_stay_cached_after_a_failure(tmp_path: Path) -> None:
    client = FakeClient([None, auth_error()])

    with make_embedder(tmp_path, client) as embedder:
        with pytest.raises(openai.AuthenticationError):
            embedder.embed(["a", "bb", "ccc"])
        result = embedder.embed(["a", "bb", "ccc"])

    assert (result.hits, result.misses) == (2, 1)
    assert client.calls[-1][1] == ["ccc"]


def status_error(status: int, headers: dict[str, str] | None = None) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://test.invalid")
    response = httpx.Response(status, request=request, headers=headers)
    return openai.APIStatusError("failed", response=response, body=None)


@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        (connection_error(), True),
        (openai.APITimeoutError(request=httpx.Request("POST", "https://test.invalid")), True),
        (status_error(408), True),
        (status_error(409), True),
        (status_error(429), True),
        (status_error(503), True),
        (status_error(400), False),
        (auth_error(), False),
    ],
)
def test_is_retryable(error: Exception, retryable: bool) -> None:
    assert is_retryable(error) is retryable


@pytest.mark.parametrize(
    ("headers", "attempt", "delay"),
    [
        ({"Retry-After": "20"}, 0, 21.0),
        ({"Retry-After": "0"}, 1, 2.0),  # never shorter than the backoff
        ({"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}, 0, 1.0),  # a date in the past
        ({"Retry-After": "soon"}, 0, 1.0),  # unreadable, so ignored
    ],
)
def test_retry_delay_follows_the_retry_after_header(
    headers: dict[str, str], attempt: int, delay: float
) -> None:
    assert retry_delay(status_error(429, headers), attempt) == delay


def test_retry_after_date_in_the_future() -> None:
    when = datetime.now(UTC) + timedelta(seconds=30)
    delay = retry_delay(status_error(429, {"Retry-After": format_datetime(when, usegmt=True)}), 0)
    assert 29 <= delay <= 31


def test_request_timeout_is_retried(tmp_path: Path) -> None:
    timeout = openai.APITimeoutError(request=httpx.Request("POST", "https://test.invalid"))
    client = FakeClient([timeout, status_error(408)])

    with make_embedder(tmp_path, client) as embedder:
        assert embedder.embed(["a"]).vectors == [vector_for("a")]

    assert len(client.calls) == 3


class BadReplyClient(FakeClient):
    def __init__(self, data: list[SimpleNamespace]) -> None:
        super().__init__()
        self.data = data

    def create(self, model: str, input: list[str]) -> SimpleNamespace:
        self.calls.append((model, list(input)))
        return SimpleNamespace(data=self.data)


@pytest.mark.parametrize(
    "data",
    [
        [],  # fewer vectors than texts
        [SimpleNamespace(index=0, embedding=None), SimpleNamespace(index=1, embedding=[1.0])],
        [SimpleNamespace(index=0, embedding=[1.0]), SimpleNamespace(index=1, embedding=[1.0, 2.0])],
    ],
)
def test_malformed_reply_raises_and_is_not_cached(
    tmp_path: Path, data: list[SimpleNamespace]
) -> None:
    with make_embedder(tmp_path, BadReplyClient(data)) as embedder:
        with pytest.raises(EmbeddingError):
            embedder.embed(["a", "bb"])
        assert embedder._read(text_key("a")) is None


def test_embedder_can_be_shared_between_threads(tmp_path: Path) -> None:
    with make_embedder(tmp_path, FakeClient()) as embedder:
        embedder.embed(["warm"])  # opened on this thread, used from others below
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda n: embedder.embed([f"text {n}", "warm"]), range(32)))

    assert [result.vectors[0] for result in results] == [vector_for(f"text {n}") for n in range(32)]


def test_from_config_sets_a_request_timeout(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_KEY", "test-key")
    created: dict = {}

    def fake_openai(**kwargs):
        created.update(kwargs)
        return FakeClient()

    monkeypatch.setattr("openai.OpenAI", fake_openai)
    with Embedder.from_config(load_config(config_path)) as embedder:
        embedder.embed(["a"])

    assert (created["timeout"], created["max_retries"]) == (60.0, 0)


def test_from_config_needs_a_key_only_on_a_cache_miss(config_path: Path) -> None:
    config = load_config(config_path)

    with Embedder.from_config(config) as embedder:
        assert (embedder.model, embedder.batch_size) == ("gemini-embedding-001", 100)
        assert embedder.embed([]).vectors == []
        with pytest.raises(ConfigError, match="GEMINI_KEY is not set"):
            embedder.embed(["a"])
