import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag.cli import main
from rag.config import apply_overrides, load_config
from rag.ingest.embed import Embedder, EmbedResult
from rag.ingest.index import create_collection, open_client, run_ingest


def one_hot(text: str) -> list[float]:
    """A vector for each text that is orthogonal to the others, so nothing is a near-duplicate."""
    vector = [0.0] * 4096
    vector[zlib.crc32(text.encode()) % 4096] = 1.0
    return vector


class FakeEmbeddingClient:
    """Stands in for the API client, and records every text it is asked to embed."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.embeddings = self

    def create(self, model: str, input: list[str]):
        self.sent += input
        data = [SimpleNamespace(index=i, embedding=one_hot(t)) for i, t in enumerate(input)]
        return SimpleNamespace(data=data)


@pytest.fixture
def corpus(config_path: Path) -> Path:
    docs = config_path.parent / "data" / "docs"
    docs.mkdir(parents=True)
    (docs / "a.md").write_text("# A\n\nShared paragraph.\n\n# B\n\nOnly in A, and longer.")
    (docs / "b.md").write_text("# A\n\nshared   paragraph.")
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
    assert summary.near_duplicates_dropped == 0
    assert summary.average_chunk_length == (22 + 27) / 2
    assert summary.max_chunk_length == 27
    assert (summary.cache_hits, summary.cache_misses) == (0, 2)
    assert collection.count() == 2
    assert client.sent == [
        "a.md | A\n# A\n\nShared paragraph.",
        "a.md | B\n# B\n\nOnly in A, and longer.",
    ]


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


@pytest.mark.parametrize("reset", [False, True])
def test_rerun_removes_records_of_deleted_documents(
    config_path: Path, corpus: Path, reset: bool
) -> None:
    client = FakeEmbeddingClient()
    ingest(config_path, client)
    (corpus / "a.md").unlink()

    summary, collection = ingest(config_path, client, reset=reset)

    assert collection.get()["ids"] == ["headers:b.md:0"]
    assert summary.stale_records_removed == (0 if reset else 2)


def test_rerun_removes_chunks_that_became_duplicates(config_path: Path, corpus: Path) -> None:
    client = FakeEmbeddingClient()
    (corpus / "a.md").write_text("# B\n\nOnly in A, and longer.")
    _, first = ingest(config_path, client)
    assert sorted(first.get()["ids"]) == ["headers:a.md:0", "headers:b.md:0"]
    # a.md now starts with the paragraph b.md holds, so b.md's chunk becomes the duplicate.
    (corpus / "a.md").write_text("# A\n\nShared paragraph.\n\n# B\n\nOnly in A, and longer.")

    summary, collection = ingest(config_path, client)

    assert sorted(collection.get()["ids"]) == ["headers:a.md:0", "headers:a.md:1"]
    assert summary.stale_records_removed == 1


def test_empty_docs_dir_leaves_the_index_unchanged(config_path: Path, corpus: Path) -> None:
    ingest(config_path, FakeEmbeddingClient())
    for path in corpus.glob("*.md"):
        path.unlink()

    with pytest.raises(FileNotFoundError, match="no loadable"):
        ingest(config_path, FakeEmbeddingClient(), reset=True)

    config = load_config(config_path)
    assert create_collection(open_client(config.paths.chroma_dir), "headers").count() == 2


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
    for line in [
        "documents loaded:        2",
        "documents skipped:       1",
        "cache misses:            2",
    ]:
        assert line in out


def test_cli_reports_a_malformed_api_reply_without_a_traceback(
    config_path: Path,
    corpus: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class ShortReplyClient(FakeEmbeddingClient):
        def create(self, model: str, input: list[str]):
            return SimpleNamespace(data=[])

    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: ShortReplyClient())
    monkeypatch.setenv("GEMINI_KEY", "test-key")

    assert main(["ingest"]) == 1
    assert "error: asked for 2 embeddings, the API returned 0" in capsys.readouterr().err


def test_cli_without_key_gives_clear_error(
    config_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest"]) == 1
    assert "error: GEMINI_KEY is not set" in capsys.readouterr().err


def test_near_duplicate_chunks_are_dropped_and_counted(config_path: Path, corpus: Path) -> None:
    class SimilarClient(FakeEmbeddingClient):
        def create(self, model: str, input: list[str]):
            self.sent += input
            # The B section's text gets a vector 0.97 similar to the first chunk's.
            vectors = {"a.md | A": [1.0, 0.0], "a.md | B": [0.97, 0.243]}
            data = [
                SimpleNamespace(index=i, embedding=vectors[t.split("\n")[0]])
                for i, t in enumerate(input)
            ]
            return SimpleNamespace(data=data)

    summary, collection = ingest(config_path, SimilarClient())

    assert (summary.duplicates_dropped, summary.near_duplicates_dropped) == (1, 1)
    assert collection.get()["ids"] == ["headers:a.md:0"]


def write_semantic_corpus(docs: Path) -> None:
    sentences = " ".join(f"Sentence number {n} is about caching." for n in range(12))
    (docs / "a.md").write_text(f"# A\n\n{sentences}\n\n# B\n\nOnly in A, and longer.")
    (docs / "b.md").write_text("# A\n\nshared   paragraph.")


def test_semantic_ingest_creates_its_collection_and_second_run_is_all_cache(
    config_path: Path, corpus: Path
) -> None:
    write_semantic_corpus(corpus)
    client = FakeEmbeddingClient()

    first_summary, first = ingest(config_path, client, "semantic")
    sent_after_first = len(client.sent)
    second_summary, second = ingest(config_path, client, "semantic")

    assert first.name == "chunks_semantic"
    assert first_summary.cache_misses > 0
    assert (second_summary.cache_hits > 0, second_summary.cache_misses) == (True, 0)
    assert len(client.sent) == sent_after_first
    assert sorted(second.get()["ids"]) == sorted(first.get()["ids"])
    assert all(chunk_id.startswith("semantic:") for chunk_id in first.get()["ids"])
    assert second_summary.min_chunk_length <= second_summary.average_chunk_length
    assert "near-duplicates dropped:" in second_summary.format()
