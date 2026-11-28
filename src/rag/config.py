"""Load `config.yaml` and `.env` into frozen dataclasses."""

import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, get_type_hints

import yaml
from dotenv import dotenv_values

STRATEGIES = ("fixed", "headers")
MODES = ("hybrid", "dense", "sparse")
API_KEY_VAR = "GEMINI_KEY"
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


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    batch_size: int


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


@dataclass(frozen=True)
class RerankerConfig:
    model: str
    min_confidence: float
    fallback_sources: int


@dataclass(frozen=True)
class GenerationConfig:
    model: str
    temperature: float
    max_tokens: int


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    reranker: RerankerConfig
    generation: GenerationConfig
    # Kept out of repr and `to_dict` so the secret is never printed.
    api_key: str | None = field(default=None, repr=False)

    def require_api_key(self) -> str:
        """Return the API key. Call this only where the API is actually used."""
        if not self.api_key:
            raise ConfigError(
                f"{API_KEY_VAR} is not set. Export it, or copy .env.example to .env and fill it in."
            )
        return self.api_key

    def to_dict(self) -> dict[str, Any]:
        """The resolved settings as plain types, without secrets."""
        data = asdict(self)
        del data["api_key"]
        data["paths"] = {name: str(path) for name, path in data["paths"].items()}
        return data


def _build_section(cls: type, name: str, raw: Any) -> Any:
    """Build one section dataclass, rejecting missing, unknown or mistyped keys."""
    if not isinstance(raw, dict):
        raise ConfigError(f"config section '{name}' is missing or is not a mapping")
    expected = {f.name for f in fields(cls)}
    if missing := expected - raw.keys():
        raise ConfigError(f"config section '{name}' is missing keys: {sorted(missing)}")
    if unknown := raw.keys() - expected:
        raise ConfigError(f"config section '{name}' has unknown keys: {sorted(unknown, key=str)}")

    values: dict[str, Any] = {}
    for key, kind in get_type_hints(cls).items():
        value = raw[key]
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
    if not 0 <= config.chunking.chunk_overlap < config.chunking.chunk_size:
        raise ConfigError("chunking.chunk_overlap must be >= 0 and smaller than chunk_size")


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
    del section_types["api_key"]
    if unknown := raw.keys() - section_types.keys():
        raise ConfigError(f"config file has unknown sections: {sorted(unknown, key=str)}")
    sections = {
        name: _build_section(cls, name, raw.get(name)) for name, cls in section_types.items()
    }

    paths: PathsConfig = sections["paths"]
    sections["paths"] = PathsConfig(
        **{f.name: path.parent / getattr(paths, f.name) for f in fields(PathsConfig)}
    )

    api_key = os.environ.get(API_KEY_VAR) or dotenv_values(path.parent / ".env").get(API_KEY_VAR)
    config = Config(**sections, api_key=api_key or None)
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
