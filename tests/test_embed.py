import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx
import openai
import pytest
from fake_embeddings import FakeRemote, vector_for

from rag.config import ConfigError, load_config
from rag.ingest.embed import Embedder, EmbeddingError, make_remote, text_key


class BadRemote(FakeRemote):
    def __init__(self, vectors: list[list[float]]) -> None:
        super().__init__()
        self.reply = vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return self.reply


def make_embedder(
    cache_dir: Path, remote: FakeRemote, model: str = "model-a", batch_size: int = 2
) -> Embedder:
    return Embedder(model, batch_size, cache_dir, lambda: remote)


def test_sends_batches_and_keeps_input_order(tmp_path: Path) -> None:
    remote = FakeRemote()
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]

    with make_embedder(tmp_path, remote) as embedder:
        result = embedder.embed(texts)

    assert remote.batches == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert result.vectors == [vector_for(text) for text in texts]
    assert (result.hits, result.misses) == (0, 5)


def test_second_run_is_served_from_the_cache(tmp_path: Path) -> None:
    with make_embedder(tmp_path / "cache", FakeRemote()) as embedder:
        first = embedder.embed(["a", "bb", "ccc"])

    def no_remote() -> None:
        raise AssertionError("a cached run must not create a client")

    with Embedder("model-a", 2, tmp_path / "cache", no_remote) as embedder:
        second = embedder.embed(["a", "bb", "ccc"])

    assert second.vectors == first.vectors
    assert (second.hits, second.misses) == (3, 0)


def test_only_new_text_is_sent(tmp_path: Path) -> None:
    remote = FakeRemote()
    with make_embedder(tmp_path, remote) as embedder:
        embedder.embed(["a", "bb"])
        result = embedder.embed(["bb", "new", "a", "A "])

    assert remote.batches[-1] == ["new", "A "]  # keys are exact: case and spaces matter
    assert result.vectors == [vector_for(t) for t in ["bb", "new", "a", "A "]]
    assert (result.hits, result.misses) == (2, 2)


def test_repeated_text_is_sent_once(tmp_path: Path) -> None:
    remote = FakeRemote()
    with make_embedder(tmp_path, remote) as embedder:
        result = embedder.embed(["a", "a", "a"])

    assert remote.batches == [["a"]]
    assert result.vectors == [vector_for("a")] * 3
    assert (result.hits, result.misses) == (0, 1)


def test_cache_is_separate_for_each_model(tmp_path: Path) -> None:
    remote = FakeRemote()
    with make_embedder(tmp_path, remote, model="model-a") as embedder:
        embedder.embed(["a"])
    with make_embedder(tmp_path, remote, model="model-b") as embedder:
        result = embedder.embed(["a"])

    assert result.misses == 1
    assert remote.batches == [["a"], ["a"]]


def test_empty_input_makes_no_calls(tmp_path: Path) -> None:
    remote = FakeRemote()
    with make_embedder(tmp_path, remote) as embedder:
        result = embedder.embed([])

    assert (result.vectors, result.hits, result.misses) == ([], 0, 0)
    assert remote.batches == []


def test_finished_batches_stay_cached_after_a_failure_in_batch_3(tmp_path: Path) -> None:
    remote = FakeRemote(failures={3: RuntimeError("down")})
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]

    with make_embedder(tmp_path, remote) as embedder:
        with pytest.raises(RuntimeError):
            embedder.embed(texts)
        result = embedder.embed(texts)

    # Batches 1 and 2 were written as they arrived; only the last text is sent again.
    assert (result.hits, result.misses) == (4, 1)
    assert remote.batches[-1] == ["eeeee"]


@pytest.mark.parametrize(
    "reply",
    [
        [],  # fewer vectors than texts
        [[], [1.0]],
        [[1.0], [1.0, 2.0]],
    ],
)
def test_malformed_reply_raises_and_is_not_cached(tmp_path: Path, reply: list) -> None:
    with make_embedder(tmp_path, BadRemote(reply)) as embedder:
        with pytest.raises(EmbeddingError):
            embedder.embed(["a", "bb"])
        assert embedder._read(text_key("a")) is None


def test_embedder_can_be_shared_between_threads(tmp_path: Path) -> None:
    with make_embedder(tmp_path, FakeRemote()) as embedder:
        embedder.embed(["warm"])  # opened on this thread, used from others below
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda n: embedder.embed([f"text {n}", "warm"]), range(32)))

    assert [result.vectors[0] for result in results] == [vector_for(f"text {n}") for n in range(32)]


def test_embeddings_interface_serves_repeated_text_from_the_cache(tmp_path: Path) -> None:
    remote = FakeRemote()
    with make_embedder(tmp_path, remote, batch_size=100) as embedder:
        first = embedder.embed_documents(["one", "two"])
        again = embedder.embed_documents(["two", "one"])
        query = embedder.embed_query("one")

    assert remote.sent == ["one", "two"]
    assert again == [first[1], first[0]]
    assert query == first[0]
    assert (embedder.hits, embedder.misses) == (3, 2)


def test_from_config_needs_a_key_only_on_a_cache_miss(config_path: Path) -> None:
    config = load_config(config_path)

    with Embedder.from_config(config) as embedder:
        assert (embedder.model, embedder.batch_size) == ("gemini-embedding-001", 100)
        assert embedder.embed([]).vectors == []
        with pytest.raises(ConfigError, match="GEMINI_KEY is not set"):
            embedder.embed(["a"])


# The tests below run the real `OpenAIEmbeddings` against a fake server.


class Server:
    """Answers `/embeddings` requests. `outcomes` are queued HTTP responses; none means OK."""

    def __init__(self, *outcomes: httpx.Response) -> None:
        self.outcomes = list(outcomes)
        self.bodies: list[dict] = []
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        if self.outcomes:
            return self.outcomes.pop(0)
        texts = body["input"]
        data = [
            {"object": "embedding", "index": i, "embedding": vector_for(t)}
            for i, t in enumerate(texts)
        ]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "model": body["model"],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )


@pytest.fixture
def wired(config_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_KEY", "test-key")
    config = load_config(config_path)

    def build(server: Server, batch_size: int = 2) -> Embedder:
        sized = replace(config, embedding=replace(config.embedding, batch_size=batch_size))
        return Embedder(
            sized.embedding.model,
            batch_size,
            config.paths.cache_dir,
            lambda: make_remote(sized, http_client=server.client),
        )

    return build


def test_requests_hold_at_most_batch_size_texts(wired) -> None:
    server = Server()
    texts = [f"text {n}" for n in range(5)]

    with wired(server, batch_size=2) as embedder:
        result = embedder.embed(texts)

    assert [len(body["input"]) for body in server.bodies] == [2, 2, 1]
    assert all(isinstance(text, str) for body in server.bodies for text in body["input"])
    assert result.vectors == [vector_for(t) for t in texts]


def test_a_rate_limit_is_retried_with_the_sdk(wired) -> None:
    limited = httpx.Response(
        429, json={"error": {"message": "slow down"}}, headers={"retry-after": "0"}
    )
    server = Server(limited, limited)

    with wired(server) as embedder:
        result = embedder.embed(["a"])

    assert len(server.bodies) == 3  # two refusals, then the answer
    assert result.vectors == [vector_for("a")]


def test_a_permanent_error_is_raised_at_once(wired) -> None:
    server = Server(httpx.Response(401, json={"error": {"message": "bad key"}}))

    with wired(server) as embedder, pytest.raises(openai.AuthenticationError):
        embedder.embed(["a"])

    assert len(server.bodies) == 1


def test_a_request_with_a_cache_hit_makes_no_request(wired) -> None:
    server = Server()
    with wired(server) as embedder:
        embedder.embed(["a"])
        embedder.embed(["a"])

    assert len(server.bodies) == 1
