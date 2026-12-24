"""Load `config.yaml` and `.env` into frozen dataclasses."""

import os
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, get_type_hints

import yaml
from dotenv import dotenv_values

STRATEGIES = ("fixed", "headers", "semantic")
MODES = ("hybrid", "dense", "sparse")
# Gemini's OpenAI-compatible endpoint rejects "minimal"; "none" turns thinking off.
# "omit" leaves the parameter out of the request, for providers that reject it.
REASONING_EFFORTS = ("omit", "none", "low", "medium", "high")
COHERE_EFFORTS = ("omit", "none", "high")
API_KEY_VAR = "GEMINI_KEY"
LANGFUSE_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")
TRACING_MODES = ("auto", True, False)
# Gemini is the only provider. Its OpenAI-compatible endpoint lets us use the `openai` package.
API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class ConfigError(Exception):
    """The configuration is missing something or holds an invalid value."""


@dataclass(frozen=True)
class PathsConfig:
    docs_dir: Path
    chroma_dir: Path
    cache_dir: Path


@dataclass(frozen=True)
class ChunkingConfig:
    strategy: str
    chunk_size: int
    chunk_overlap: int
    semantic_breakpoint_percentile: float
    semantic_min_chars: int


@dataclass(frozen=True)
class DedupConfig:
    near_dup_threshold: float


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    batch_size: int
    request_timeout: float


@dataclass(frozen=True)
class RetrievalConfig:
    mode: str
    k_dense: int
    k_sparse: int
    rrf_k: int
    weight_dense: float
    weight_sparse: float
    use_reranker: bool
    rerank_candidates: int
    final_k: int
    max_per_section: int  # 0 = off


@dataclass(frozen=True)
class RerankerConfig:
    model: str
    revision: str
    min_confidence: float
    fallback_sources: int


@dataclass(frozen=True)
class ConfidenceConfig:
    weight_retrieval: float
    weight_citations: float
    weight_completeness: float
    min_term_overlap: float


@dataclass(frozen=True)
class GenerationConfig:
    model: str
    temperature: float
    max_tokens: int
    reasoning_effort: str
    request_timeout: float  # seconds; the judge uses the same value
    # Optional: another OpenAI-compatible provider. The key is read from this variable.
    base_url: str = API_BASE_URL
    api_key_env: str = API_KEY_VAR


@dataclass(frozen=True)
class JudgeConfig:
    model: str
    max_tokens: int
    reasoning_effort: str
    # Optional: put the judge on another provider, so it doesn't share the answer model's quota.
    base_url: str = API_BASE_URL
    api_key_env: str = API_KEY_VAR


@dataclass(frozen=True)
class TracingConfig:
    enabled: str | bool  # "auto" (on when both Langfuse keys are set), true or false
    chunk_text_chars: int


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    chunking: ChunkingConfig
    dedup: DedupConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    reranker: RerankerConfig
    confidence: ConfidenceConfig
    generation: GenerationConfig
    judge: JudgeConfig
    tracing: TracingConfig
    # Kept out of repr and `to_dict` so the secrets are never printed.
    api_key: str | None = field(default=None, repr=False)
    # Keys for other providers named by `api_key_env`, by variable name.
    extra_keys: dict[str, str] = field(default_factory=dict, repr=False)
    # The `LANGFUSE_*` variables that are set, from the environment or `.env`.
    langfuse_env: dict[str, str] = field(default_factory=dict, repr=False)

    def require_api_key(self, var: str = API_KEY_VAR) -> str:
        """Return the API key held in `var`. Call this only where the API is actually used."""
        key = self.api_key if var == API_KEY_VAR else self.extra_keys.get(var)
        if not key:
            raise ConfigError(
                f"{var} is not set. Export it, or copy .env.example to .env and fill it in."
            )
        return key

    def to_dict(self) -> dict[str, Any]:
        """The resolved settings as plain types, without secrets."""
        data = asdict(self)
        del data["api_key"], data["extra_keys"], data["langfuse_env"]
        data["paths"] = {name: str(path) for name, path in data["paths"].items()}
        return data


def _build_section(cls: type, name: str, raw: Any) -> Any:
    """Build one section dataclass, rejecting missing, unknown or mistyped keys."""
    if not isinstance(raw, dict):
        raise ConfigError(f"config section '{name}' is missing or is not a mapping")
    expected = {f.name for f in fields(cls)}
    required = {f.name for f in fields(cls) if f.default is MISSING}
    if missing := required - raw.keys():
        raise ConfigError(f"config section '{name}' is missing keys: {sorted(missing)}")
    if unknown := raw.keys() - expected:
        raise ConfigError(f"config section '{name}' has unknown keys: {sorted(unknown, key=str)}")

    values: dict[str, Any] = {}
    for key, kind in get_type_hints(cls).items():
        if key not in raw:  # an optional key left out keeps its default
            continue
        value = raw[key]
        if kind == str | bool:
            # YAML reads `true` and `false` as booleans, and `auto` as a string.
            if value not in TRACING_MODES or isinstance(value, int) and not isinstance(value, bool):
                raise ConfigError(f"config value '{name}.{key}' must be one of auto, true, false")
            values[key] = value
            continue
        if kind is Path:
            valid = isinstance(value, str)
        elif kind is float:
            valid = isinstance(value, int | float) and not isinstance(value, bool)
        else:
            valid = type(value) is kind
        if not valid:
            raise ConfigError(f"config value '{name}.{key}' has the wrong type: {value!r}")
        values[key] = kind(value)
    return cls(**values)


def _validate(config: Config) -> None:
    if config.chunking.strategy not in STRATEGIES:
        raise ConfigError(f"chunking.strategy must be one of {STRATEGIES}")
    if config.retrieval.mode not in MODES:
        raise ConfigError(f"retrieval.mode must be one of {MODES}")
    if config.generation.reasoning_effort not in REASONING_EFFORTS:
        raise ConfigError(f"generation.reasoning_effort must be one of {REASONING_EFFORTS}")
    if config.judge.reasoning_effort not in REASONING_EFFORTS:
        raise ConfigError(f"judge.reasoning_effort must be one of {REASONING_EFFORTS}")
    for name in ("generation", "judge"):
        section = getattr(config, name)
        # Cohere's compatibility API accepts only these; anything else fails every request.
        if "cohere" in section.base_url.lower() and section.reasoning_effort not in COHERE_EFFORTS:
            raise ConfigError(
                f"{name}.reasoning_effort must be one of {COHERE_EFFORTS} for Cohere, "
                f"not {section.reasoning_effort!r}"
            )
    if config.tracing.chunk_text_chars < 0:
        raise ConfigError("tracing.chunk_text_chars must be >= 0")
    if not 0 <= config.chunking.chunk_overlap < config.chunking.chunk_size:
        raise ConfigError("chunking.chunk_overlap must be >= 0 and smaller than chunk_size")
    if not 0 < config.chunking.semantic_breakpoint_percentile <= 100:
        raise ConfigError("chunking.semantic_breakpoint_percentile must be above 0 and at most 100")
    if not 0 <= config.chunking.semantic_min_chars < config.chunking.chunk_size:
        raise ConfigError("chunking.semantic_min_chars must be >= 0 and smaller than chunk_size")
    confidence = config.confidence
    weights = [
        confidence.weight_retrieval,
        confidence.weight_citations,
        confidence.weight_completeness,
    ]
    if min(weights) < 0 or sum(weights) == 0:
        raise ConfigError("confidence weights must be >= 0, and not all 0")
    if not 0 < confidence.min_term_overlap <= 1:
        raise ConfigError("confidence.min_term_overlap must be above 0 and at most 1")
    retrieval = config.retrieval
    for name in ("k_dense", "k_sparse", "rerank_candidates", "final_k"):
        if getattr(retrieval, name) < 1:
            raise ConfigError(f"retrieval.{name} must be at least 1")
    if retrieval.final_k > retrieval.rerank_candidates:
        raise ConfigError("retrieval.final_k must not be larger than rerank_candidates")
    if retrieval.max_per_section < 0:
        raise ConfigError("retrieval.max_per_section must be >= 0 (0 turns the cap off)")
    if retrieval.rrf_k < 0:
        raise ConfigError("retrieval.rrf_k must be >= 0")
    if min(retrieval.weight_dense, retrieval.weight_sparse) < 0:
        raise ConfigError("retrieval weights must be >= 0")
    if retrieval.mode == "hybrid" and retrieval.weight_dense + retrieval.weight_sparse == 0:
        raise ConfigError("retrieval weights must not both be 0 in hybrid mode")
    if not 0 <= config.reranker.min_confidence <= 1:
        raise ConfigError("reranker.min_confidence must be between 0 and 1")
    if config.reranker.fallback_sources < 1:
        raise ConfigError("reranker.fallback_sources must be at least 1")
    if not config.reranker.revision.strip():
        raise ConfigError("reranker.revision must name a model version (a commit hash)")
    if config.embedding.batch_size < 1:
        raise ConfigError("embedding.batch_size must be at least 1")
    if config.generation.request_timeout <= 0:
        raise ConfigError("generation.request_timeout must be above 0")
    if config.embedding.request_timeout <= 0:
        raise ConfigError("embedding.request_timeout must be above 0")
    if not 0 < config.dedup.near_dup_threshold <= 1:
        raise ConfigError("dedup.near_dup_threshold must be above 0 and at most 1")


def load_config(path: str | Path = "config.yaml") -> Config:
    """Load the config file, plus the API key from the environment or `.env`.

    `.env` is looked up next to the config file, and a variable already set in the
    environment wins over it. Relative entries under `paths` are resolved against the
    config file's directory.
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"config file is not valid YAML: {error}") from error
    if not isinstance(raw, dict):
        raise ConfigError(f"config file must contain a mapping: {path}")

    section_types = get_type_hints(Config)
    del section_types["api_key"], section_types["langfuse_env"], section_types["extra_keys"]
    if unknown := raw.keys() - section_types.keys():
        raise ConfigError(f"config file has unknown sections: {sorted(unknown, key=str)}")
    sections = {
        name: _build_section(cls, name, raw.get(name)) for name, cls in section_types.items()
    }

    paths: PathsConfig = sections["paths"]
    sections["paths"] = PathsConfig(
        **{f.name: path.parent / getattr(paths, f.name) for f in fields(PathsConfig)}
    )

    dotenv = dotenv_values(path.parent / ".env")
    api_key = os.environ.get(API_KEY_VAR) or dotenv.get(API_KEY_VAR)
    langfuse_env = {
        name: v for name in LANGFUSE_VARS if (v := os.environ.get(name) or dotenv.get(name))
    }
    other_vars = {sections[name].api_key_env for name in ("generation", "judge")} - {API_KEY_VAR}
    extra_keys = {name: v for name in other_vars if (v := os.environ.get(name) or dotenv.get(name))}
    config = Config(
        **sections, api_key=api_key or None, extra_keys=extra_keys, langfuse_env=langfuse_env
    )
    _validate(config)
    return config


def apply_overrides(
    config: Config,
    strategy: str | None = None,
    mode: str | None = None,
    use_reranker: bool | None = None,
) -> Config:
    """Return a copy of `config` with CLI overrides applied. `None` keeps the file value."""
    if strategy is not None:
        config = replace(config, chunking=replace(config.chunking, strategy=strategy))
    if mode is not None:
        config = replace(config, retrieval=replace(config.retrieval, mode=mode))
    if use_reranker is not None:
        config = replace(config, retrieval=replace(config.retrieval, use_reranker=use_reranker))
    _validate(config)
    return config
