from pathlib import Path
from types import SimpleNamespace

import pytest

from rag.cli import main
from rag.config import apply_overrides, load_config
from rag.ingest.embed import Embedder, EmbedResult
from rag.ingest.index import create_collection, open_client, run_ingest


class FakeEmbeddingClient:
    """Stands in for the API client, and records every text it is asked to embed."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.embeddings = self

    def create(self, model: str, input: list[str]):
        self.sent += input
        data = [SimpleNamespace(index=i, embedding=[1.0, len(t)]) for i, t in enumerate(input)]
        return SimpleNamespace(data=data)


@pytest.fixture
def corpus(config_path: Path) -> Path:
    docs = config_path.parent / "data" / "docs"
    docs.mkdir(parents=True)
    (docs / "a.md").write_text("# A\n\nShared paragraph.\n\n# B\n\nOnly in A, and longer.")
    (docs / "b.md").write_text("# C\n\nshared   paragraph.")
    (docs / "notes.txt").write_text("not part of the corpus")
    return docs


def ingest(config_path: Path, client: FakeEmbeddingClient, strategy="headers", reset=False):
    config = apply_overrides(load_config(config_path), strategy=strategy)
    with Embedder("m", 100, config.paths.cache_dir, lambda: client) as embedder:
        summary = run_ingest(config, embedder, reset=reset)
    collection = create_collection(open_client(config.paths.chroma_dir), strategy)
    return summary, collection


def test_summary_counts(config_path: Path, corpus: Path) -> None:
    client = FakeEmbeddingClient()

    summary, collection = ingest(config_path, client)

    assert (summary.documents_loaded, summary.documents_skipped) == (2, 1)
    assert (summary.chunks_created, summary.duplicates_dropped) == (3, 1)
    assert summary.average_chunk_length == (17 + 22) / 2
    assert summary.max_chunk_length == 22
    assert (summary.cache_hits, summary.cache_misses) == (0, 2)
    assert collection.count() == 2
    assert client.sent == ["a.md | A\nShared paragraph.", "a.md | B\nOnly in A, and longer."]


def test_second_run_has_no_misses_and_same_ids(config_path: Path, corpus: Path) -> None:
    client = FakeEmbeddingClient()
    _, first = ingest(config_path, client)
    first_ids = sorted(first.get()["ids"])

    summary, second = ingest(config_path, client)

    assert (summary.cache_hits, summary.cache_misses) == (2, 0)
    assert len(client.sent) == 2
    assert sorted(second.get()["ids"]) == first_ids


def test_each_strategy_gets_its_own_collection(config_path: Path, corpus: Path) -> None:
    client = FakeEmbeddingClient()
    _, headers = ingest(config_path, client, "headers")
    _, fixed = ingest(config_path, client, "fixed")

    assert (headers.name, fixed.name) == ("chunks_headers", "chunks_fixed")
    assert (headers.count(), fixed.count()) == (2, 2)


def test_reset_removes_records_of_deleted_documents(config_path: Path, corpus: Path) -> None:
    client = FakeEmbeddingClient()
    ingest(config_path, client)
    (corpus / "a.md").unlink()

    _, without_reset = ingest(config_path, client)
    assert without_reset.count() == 3  # the old records of a.md stay, plus b.md's chunk

    _, with_reset = ingest(config_path, client, reset=True)
    assert with_reset.get()["ids"] == ["headers:b.md:0"]


def test_failed_embedding_does_not_wipe_the_collection(config_path: Path, corpus: Path) -> None:
    ingest(config_path, FakeEmbeddingClient())

    class FailingEmbedder:
        def embed(self, texts: list[str]) -> EmbedResult:
            raise RuntimeError("API down")

    config = load_config(config_path)
    with pytest.raises(RuntimeError):
        run_ingest(config, FailingEmbedder(), reset=True)

    assert create_collection(open_client(config.paths.chroma_dir), "headers").count() == 2


def test_cli_prints_summary(
    config_path: Path,
    corpus: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: FakeEmbeddingClient())
    monkeypatch.setenv("GEMINI_KEY", "test-key")

    assert main(["ingest", "--strategy", "fixed", "--reset"]) == 0

    out = capsys.readouterr().out
    assert "Ingested into chunks_fixed" in out
    for line in ["documents loaded:     2", "documents skipped:    1", "cache misses:         2"]:
        assert line in out


def test_cli_without_key_gives_clear_error(
    config_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest"]) == 1
    assert "error: GEMINI_KEY is not set" in capsys.readouterr().err
