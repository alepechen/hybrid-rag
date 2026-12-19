import sys
from pathlib import Path

import pytest

from rag import tracing
from rag.config import ConfigError, apply_overrides, load_config
from rag.models import Chunk, ScoredChunk

KEYS = {"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk"}


def _chunk() -> ScoredChunk:
    chunk = Chunk("c1", "x" * 500, "a.md", "A > B", None, 0, "headers", "h")
    return ScoredChunk(chunk=chunk, score=0.5, ranks={"dense": 1, "rerank": 0.5})


def _with_env(config_path: Path, monkeypatch: pytest.MonkeyPatch, env: dict[str, str]):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return load_config(config_path)


def test_auto_is_off_without_keys(config_path: Path) -> None:
    assert tracing.configure(load_config(config_path)) is False


def test_auto_is_off_with_one_key(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _with_env(config_path, monkeypatch, {"LANGFUSE_PUBLIC_KEY": "pk"})
    assert tracing.configure(config) is False


def test_auto_is_on_with_both_keys(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _with_env(config_path, monkeypatch, KEYS)
    try:
        assert tracing.configure(config) is True
    finally:
        monkeypatch.setattr(tracing, "_state", tracing._State())


def test_true_without_keys_is_an_error(config_path: Path) -> None:
    config_path.write_text(config_path.read_text().replace("enabled: auto", "enabled: true"))
    with pytest.raises(ConfigError, match="LANGFUSE"):
        tracing.configure(load_config(config_path))


def test_false_wins_over_keys(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path.write_text(config_path.read_text().replace("enabled: auto", "enabled: false"))
    assert tracing.configure(_with_env(config_path, monkeypatch, KEYS)) is False


@pytest.mark.parametrize("bad", ["maybe", "1"])
def test_bad_enabled_value_is_rejected(config_path: Path, bad: str) -> None:
    config_path.write_text(config_path.read_text().replace("enabled: auto", f"enabled: {bad}"))
    with pytest.raises(ConfigError):
        load_config(config_path)


def test_off_means_plain_client_and_no_langfuse_import(config_path: Path) -> None:
    sys.modules.pop("langfuse", None)

    @tracing.observe("f")
    def f(x: int) -> int:
        tracing.record(input=x)
        with tracing.trace_metadata():
            return x + 1

    assert f(1) == 2
    client = tracing.get_llm_client(api_key="k", timeout=12.5)
    assert type(client).__module__.startswith("openai")
    assert client.timeout == 12.5
    tracing.flush()
    assert "langfuse" not in sys.modules


def test_chunk_summaries_cut_text(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracing._state, "chunk_text_chars", 300)
    [summary] = tracing.chunk_summaries([_chunk()])
    assert len(summary["text"]) == 300
    assert summary["ranks"] == {"dense": 1, "rerank": 0.5}

    monkeypatch.setattr(tracing._state, "chunk_text_chars", 0)
    [summary] = tracing.chunk_summaries([_chunk()])
    assert "text" not in summary and summary["id"] == "c1"


def test_config_hash_follows_settings(config_path: Path) -> None:
    config = load_config(config_path)
    assert tracing.config_hash(config) == tracing.config_hash(load_config(config_path))
    assert tracing.config_hash(config) != tracing.config_hash(apply_overrides(config, mode="dense"))


def test_set_run_rejects_unknown_tag() -> None:
    with pytest.raises(ValueError):
        tracing.set_run("web")


def test_question_context_is_scoped() -> None:
    with tracing.question_context("q1"):
        assert tracing._question_id.get() == "q1"
    assert tracing._question_id.get() is None


def test_trace_url_is_none_when_off() -> None:
    assert tracing.trace_url() is None
