from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from rag import cli
from rag.cli import main
from rag.config import Config, ConfigError, apply_overrides, load_config


@pytest.fixture
def asked_with(monkeypatch: pytest.MonkeyPatch) -> list[Config]:
    """Records the config that `rag ask` resolved, without running the question."""
    configs: list[Config] = []
    monkeypatch.setattr(cli, "_ask", lambda config, *args, **kwargs: configs.append(config) or 0)
    return configs


def test_config_loads(config_path: Path) -> None:
    config = load_config(config_path)

    assert config.chunking.strategy == "headers"
    assert config.chunking.chunk_size == 800
    assert config.retrieval.mode == "hybrid"
    assert config.retrieval.weight_dense == 0.7
    assert config.paths.docs_dir == config_path.parent / "data/docs"


def test_config_is_frozen(config_path: Path) -> None:
    config = load_config(config_path)

    with pytest.raises(FrozenInstanceError):
        config.retrieval.mode = "dense"  # type: ignore[misc]


def test_overrides_win(config_path: Path) -> None:
    original = load_config(config_path)

    config = apply_overrides(original, strategy="fixed", mode="dense")

    assert config.chunking.strategy == "fixed"
    assert config.retrieval.mode == "dense"
    assert original.chunking.strategy == "headers"
    assert original.retrieval.mode == "hybrid"


def test_reranker_can_be_turned_off(config_path: Path) -> None:
    config = load_config(config_path)

    assert config.retrieval.use_reranker is True
    assert apply_overrides(config, use_reranker=False).retrieval.use_reranker is False


@pytest.mark.parametrize(
    ("file_value", "flags", "resolved"),
    [
        ("true", [], True),
        ("true", ["--no-rerank"], False),
        ("false", [], False),
    ],
)
def test_cli_no_rerank_flag(
    config_path: Path,
    asked_with: list[Config],
    file_value: str,
    flags: list[str],
    resolved: bool,
) -> None:
    text = config_path.read_text()
    config_path.write_text(text.replace("use_reranker: true", f"use_reranker: {file_value}"))

    assert main(["ask", "x", *flags]) == 0
    assert asked_with[0].retrieval.use_reranker is resolved


def test_no_overrides_keeps_file_values(config_path: Path) -> None:
    config = load_config(config_path)

    assert apply_overrides(config) == config


def test_invalid_override_is_rejected(config_path: Path) -> None:
    with pytest.raises(ConfigError, match="retrieval.mode"):
        apply_overrides(load_config(config_path), mode="magic")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("  rrf_k: 60\n", "", "missing keys"),
        ("  rrf_k: 60\n", "  rrf_k: 60\n  typo: 1\n", "unknown keys"),
        ("chunk_size: 800", "chunk_size: big", "wrong type"),
        ("chunk_overlap: 120", "chunk_overlap: 800", "chunk_overlap"),
        ("strategy: headers", "strategy: bogus", "chunking.strategy"),
        ("percentile: 95", "percentile: 120", "semantic_breakpoint_percentile"),
        ("semantic_min_chars: 200", "semantic_min_chars: 800", "semantic_min_chars"),
        ("near_dup_threshold: 0.95", "near_dup_threshold: 1.5", "near_dup_threshold"),
        ("weight_citations: 0.3", "weight_citations: -1", "confidence weights"),
        ("min_term_overlap: 0.5", "min_term_overlap: 0", "min_term_overlap"),
        ("  near_dup_threshold: 0.95", "  near_dup: 0.95", "dedup"),
        ("k_dense: 10", "k_dense: 0", "k_dense must be at least 1"),
        ("k_sparse: 10", "k_sparse: -1", "k_sparse must be at least 1"),
        ("rerank_candidates: 20", "rerank_candidates: 0", "rerank_candidates must be at least 1"),
        ("final_k: 5", "final_k: 0", "final_k must be at least 1"),
        ("final_k: 5", "final_k: 21", "final_k must not be larger than rerank_candidates"),
        ("rrf_k: 60", "rrf_k: -1", "rrf_k"),
        ("max_per_section: 0", "max_per_section: -1", "max_per_section must be >= 0"),
        ("weight_dense: 0.7", "weight_dense: -0.7", "retrieval weights must be >= 0"),
        ("min_confidence: 0.30", "min_confidence: 1.5", "min_confidence"),
        ("fallback_sources: 3", "fallback_sources: 0", "fallback_sources"),
        ("revision: 233902d25c440f23af6f7d6e94d2946bac0bee0a", 'revision: " "', "revision"),
        ("request_timeout: 60", "request_timeout: 0", "request_timeout"),
        ("batch_size: 100", "batch_size: 0", "batch_size"),
        (
            "request_timeout: 60 # seconds to wait for one LLM",
            "request_timeout: -1 #",
            "generation",
        ),
    ],
)
def test_bad_config_gives_clear_error(config_path: Path, old: str, new: str, message: str) -> None:
    config_path.write_text(config_path.read_text().replace(old, new))

    with pytest.raises(ConfigError, match=message):
        load_config(config_path)


@pytest.mark.parametrize("effort", ["low", "medium"])
def test_cohere_rejects_reasoning_efforts_it_does_not_accept(
    config_path: Path, effort: str
) -> None:
    text = config_path.read_text().replace("reasoning_effort: omit", f"reasoning_effort: {effort}")

    config_path.write_text(text)

    with pytest.raises(ConfigError, match=r"judge.reasoning_effort must be one of .* for Cohere"):
        load_config(config_path)


def test_missing_api_key_fails_only_when_required(config_path: Path) -> None:
    config = load_config(config_path)

    with pytest.raises(ConfigError, match="GEMINI_KEY is not set"):
        config.require_api_key()


def test_api_key_is_read_from_dotenv(config_path: Path) -> None:
    (config_path.parent / ".env").write_text("GEMINI_KEY=from-dotenv\n")

    assert load_config(config_path).require_api_key() == "from-dotenv"


def test_environment_wins_over_dotenv(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (config_path.parent / ".env").write_text("GEMINI_KEY=from-dotenv\n")
    monkeypatch.setenv("GEMINI_KEY", "from-env")

    assert load_config(config_path).require_api_key() == "from-env"


def test_api_key_is_never_shown(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_KEY", "super-secret")
    config = load_config(config_path)

    assert "super-secret" not in repr(config)
    assert "super-secret" not in str(config.to_dict())


def test_eval_reports_a_missing_questions_file(
    config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval"]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_cli_override_reaches_ask(config_path: Path, asked_with: list[Config]) -> None:
    assert main(["ask", "x", "--mode", "dense", "--strategy", "fixed"]) == 0

    config = asked_with[0]
    assert (config.retrieval.mode, config.chunking.strategy) == ("dense", "fixed")


def test_cli_reports_missing_config(config_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config_path.unlink()

    assert main(["eval"]) == 1
    assert "config file not found" in capsys.readouterr().err


def test_reasoning_effort_must_be_a_known_level(config_path: Path) -> None:
    config_path.write_text(
        config_path.read_text().replace("reasoning_effort: low", "reasoning_effort: minimal")
    )
    with pytest.raises(ConfigError, match="reasoning_effort"):
        load_config(config_path)


def test_both_weights_zero_is_rejected_only_in_hybrid_mode(config_path: Path) -> None:
    text = config_path.read_text()
    text = text.replace("weight_dense: 0.7", "weight_dense: 0").replace(
        "weight_sparse: 0.3", "weight_sparse: 0"
    )
    config_path.write_text(text)

    with pytest.raises(ConfigError, match="must not both be 0"):
        load_config(config_path)
    config_path.write_text(text.replace("mode: hybrid", "mode: dense"))
    assert load_config(config_path).retrieval.mode == "dense"
