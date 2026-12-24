import os
import sys
import uuid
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


def test_off_means_no_spans_no_callbacks_and_no_langfuse_import(config_path: Path) -> None:
    sys.modules.pop("langfuse", None)

    with tracing.request("ask", input="q") as run:
        with tracing.span("retrieve") as child:
            child.update(output=1)
        run.update(output=2)
        tracing.set_output(3)
    assert run.trace_id is None
    assert tracing.callbacks() == []
    tracing.flush()
    assert "langfuse" not in sys.modules


def test_langsmith_is_turned_off_even_when_the_environment_turns_it_on(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = [
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_TRACING_V2",
        "LANGCHAIN_TRACING",
    ]
    for name in names:
        monkeypatch.setenv(name, "true")

    tracing.configure(load_config(config_path))

    assert [os.environ[name] for name in names] == ["false"] * 4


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


# The tests below run Langfuse for real, with the spans collected in memory instead of sent.


@pytest.fixture
def spans(config_path: Path, monkeypatch: pytest.MonkeyPatch):
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    # Langfuse keeps its clients in a process-wide registry, and `get_client()` finds none
    # when there are several. So each test starts with an empty registry.
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager._instances.clear()
    public_key = f"pk-{uuid.uuid4().hex}"
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public_key)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:1")
    client = Langfuse(public_key=public_key, secret_key="sk", tracer_provider=provider)
    tracing.configure(load_config(config_path))
    yield exporter
    client.shutdown()
    LangfuseResourceManager._instances.clear()
    monkeypatch.setattr(tracing, "_state", tracing._State())


def _by_trace(exporter) -> dict[int, list[str]]:
    traces: dict[int, list[str]] = {}
    for span in exporter.get_finished_spans():
        traces.setdefault(span.context.trace_id, []).append(span.name)
    return traces


def test_one_request_is_one_trace_with_retrieval_generation_and_judge(spans) -> None:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from rag.generate.llm import complete

    answer_model = FakeListChatModel(responses=["It is 3 [1]."])
    judge_model = FakeListChatModel(responses=['{"supported": true}'])

    with tracing.request("ask", input={"question": "q"}) as run:
        with tracing.span("retrieve", input={"question": "q"}) as retrieval:
            retrieval.update(output={"chunks": [{"id": "c1", "score": 0.5}]})
        complete(answer_model, "system", "user")
        complete(judge_model, "system", "judge this")

    traces = _by_trace(spans)
    assert len(traces) == 1
    [names] = traces.values()
    assert names.count("ask") == 1 and "retrieve" in names
    assert len([n for n in names if "Fake" in n]) == 2  # one generation each: answer and judge
    assert run.trace_id is not None
    assert format(next(iter(traces)), "032x") == run.trace_id


def test_parallel_requests_get_different_trace_ids(spans) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def one(n: int) -> str | None:
        with tracing.request("ask", input=n) as run:
            with tracing.span("retrieve"):
                pass
            return run.trace_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(one, range(8)))

    assert len(set(ids)) == 8
    assert len(_by_trace(spans)) == 8


def test_a_langfuse_failure_does_not_fail_the_request(
    spans, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken():
        raise RuntimeError("Langfuse is down")

    monkeypatch.setattr(tracing, "_client", broken)

    with tracing.request("ask") as run, tracing.span("retrieve") as child:
        child.update(output=1)

    assert run.trace_id is None
    # A body error still reaches the caller.
    with pytest.raises(ValueError), tracing.request("ask"):
        raise ValueError("real error")
