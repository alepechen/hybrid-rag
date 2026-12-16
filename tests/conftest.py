import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def tracing_off(monkeypatch: pytest.MonkeyPatch):
    """No test sends traces, whatever keys the developer has set."""
    from rag import tracing

    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tracing, "_state", tracing._State())
    yield


@pytest.fixture
def config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the real config.yaml, isolated from the developer's `.env` and API key."""
    monkeypatch.delenv("GEMINI_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    return Path(shutil.copy(REPO_ROOT / "config.yaml", tmp_path / "config.yaml"))
