from pathlib import Path

import pytest

from rag.cli import format_debug_table, format_results, main
from rag.ingest.index import CollectionNotFoundError
from rag.models import Chunk, ScoredChunk
from rag.retrieve import pipeline
from rag.retrieve.pipeline import RetrievalResult


def scored(ranks: dict, section: str | None = None, page: int | None = None, text: str = "Body"):
    chunk = Chunk("id", text, "a.md", section, page, 0, "headers", "hash")
    return ScoredChunk(chunk, 0.5, ranks)


RESULTS = [
    scored(
        {"dense": 7, "sparse": 1, "rrf": 0.015368, "rerank": 0.99912},
        section="Config > Timeouts",
        text="First line.\n\n  Second   line. " + "x" * 200,
    ),
    scored({"dense": 1, "rrf": 0.011475}, page=3),
]


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.split("  ") if cell.strip()]


def test_debug_table_columns_and_values() -> None:
    header, rule, first, second = format_debug_table(RESULTS).split("\n")

    assert cells(header) == [
        "#",
        "source",
        "section or page",
        "dense",
        "sparse",
        "rrf",
        "rerank",
        "text",
    ]
    assert set(rule) == {"-", " "}
    assert cells(first)[:7] == ["1", "a.md", "Config > Timeouts", "7", "1", "0.0154", "0.9991"]
    assert cells(second) == ["2", "a.md", "page 3", "1", "-", "0.0115", "-", "Body"]


def test_debug_table_shows_80_characters_on_one_line() -> None:
    table = format_debug_table(RESULTS)
    header, _, first, _ = table.split("\n")

    preview = first[header.index("text") :]
    assert preview == ("First line. Second line. " + "x" * 200)[:80]


def test_long_section_keeps_its_most_specific_end() -> None:
    section = "Top level title > " * 6 + "read_timeout"

    row = format_debug_table([scored({}, section=section)]).split("\n")[2]

    location = cells(row)[2]
    assert location.startswith("...") and location.endswith("> read_timeout")
    assert len(location) == 56


def test_short_list_shows_section_page_or_dash() -> None:
    results = [scored({}, section="A > B"), scored({}, page=2), scored({})]

    assert format_results(results) == "1. a.md | A > B\n2. a.md | page 2\n3. a.md | -"


class FakeRetriever:
    result = RetrievalResult(RESULTS, 0.8231)
    error: Exception | None = None
    calls: list[tuple] = []

    def __init__(self, config) -> None:
        self.config = config

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        pass

    def retrieve(self, question: str, mode: str, strategy: str) -> RetrievalResult:
        if self.error:
            raise self.error
        self.calls.append((question, mode, strategy, self.config.retrieval.use_reranker))
        return self.result


@pytest.fixture
def retriever(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> type[FakeRetriever]:
    fake = type("Fake", (FakeRetriever,), {"calls": []})
    monkeypatch.setattr(pipeline, "Retriever", fake)
    return fake


def test_cli_passes_the_options_to_the_pipeline(retriever, capsys) -> None:
    argv = ["ask", "q?", "--retrieve-only", "--mode", "sparse", "--strategy", "fixed"]

    assert main([*argv, "--no-rerank"]) == 0

    assert retriever.calls == [("q?", "sparse", "fixed", False)]
    out = capsys.readouterr().out
    assert "mode: sparse | strategy: fixed | reranker: off" in out
    assert "confidence: 0.8231" in out
    assert "not implemented" not in out


@pytest.mark.parametrize(("flags", "has_table"), [(["--debug"], True), ([], False)])
def test_cli_shows_the_table_only_with_debug(retriever, capsys, flags, has_table) -> None:
    assert main(["ask", "q?", "--retrieve-only", *flags]) == 0

    out = capsys.readouterr().out
    assert ("section or page" in out) == has_table
    assert "a.md" in out


def test_cli_says_when_nothing_matches(retriever, capsys) -> None:
    retriever.result = RetrievalResult([], 0.0)

    assert main(["ask", "q?", "--retrieve-only", "--debug"]) == 0

    out = capsys.readouterr().out
    assert "No matching chunks." in out
    assert "confidence: 0.0000" in out


def test_cli_without_reranker_has_no_confidence(retriever, capsys) -> None:
    retriever.result = RetrievalResult(RESULTS, None)

    assert main(["ask", "q?", "--retrieve-only", "--no-rerank"]) == 0

    assert "confidence: n/a (the reranker is off" in capsys.readouterr().out


def test_cli_reports_errors_without_a_traceback(retriever, capsys) -> None:
    retriever.error = CollectionNotFoundError("collection 'chunks_headers' not found")

    assert main(["ask", "q?", "--retrieve-only"]) == 1
    assert "error: collection 'chunks_headers' not found" in capsys.readouterr().err


def test_cli_rejects_an_empty_question(retriever, capsys) -> None:
    assert main(["ask", "   ", "--retrieve-only"]) == 1
    assert "question is empty" in capsys.readouterr().err
    assert retriever.calls == []


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--sweep", "--split", "test"], "only the dev split"),
        (["--diagnose", "--split", "test"], "only the dev split"),
        (["--split", "dev"], "--split works with --suite"),
        (["--sweep", "--suite", "golden"], "choose one of"),
        (["--label", "--retrieval-only"], "--retrieval-only doesn't apply"),
    ],
)
def test_eval_rejects_bad_flag_combinations(flags, message, capsys, config_path) -> None:
    assert main(["eval", *flags]) == 1
    assert message in capsys.readouterr().err
