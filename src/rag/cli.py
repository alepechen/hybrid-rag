"""Command-line interface: `rag ingest | ask | eval`."""

import argparse
import logging
import sys
from collections.abc import Sequence

import yaml

from rag.config import MODES, STRATEGIES, Config, ConfigError, apply_overrides, load_config
from rag.models import ScoredChunk

PREVIEW_CHARS = 80
MAX_LOCATION_CHARS = 56


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="Hybrid-search RAG.")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="chunk, embed and index the documents")
    ingest.add_argument("--strategy", choices=STRATEGIES, help="chunking strategy")
    ingest.add_argument("--reset", action="store_true", help="delete the collection first")

    ask = commands.add_parser("ask", help="ask a question about the documents")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=MODES, help="retrieval mode")
    ask.add_argument("--strategy", choices=STRATEGIES, help="chunking strategy")
    ask.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder reranker")
    ask.add_argument(
        "--retrieve-only", action="store_true", help="show the retrieved chunks; no LLM call"
    )
    ask.add_argument("--debug", action="store_true", help="show retrieval details")

    commands.add_parser("eval", help="run the evaluation")
    return parser


def _setup_logging() -> None:
    """Show this package's progress messages, but only warnings from libraries."""
    logging.basicConfig(format="%(message)s", level=logging.WARNING)
    logging.getLogger("rag").setLevel(logging.INFO)


def _ingest(config: Config, reset: bool) -> int:
    # Imported here so that `rag --help` does not wait for the heavy libraries to load.
    import openai

    from rag.ingest.embed import Embedder
    from rag.ingest.index import collection_name, run_ingest

    strategy = config.chunking.strategy
    try:
        with Embedder.from_config(config) as embedder:
            summary = run_ingest(config, embedder, reset=reset)
    except (ConfigError, FileNotFoundError, openai.OpenAIError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"\nIngested into {collection_name(strategy)}")
    print(summary.format())
    return 0


def _location(result: ScoredChunk) -> str:
    """The chunk's section path or page, or `-` if it has neither."""
    if result.chunk.section:
        return result.chunk.section
    return f"page {result.chunk.page}" if result.chunk.page is not None else "-"


def _shorten_left(text: str, width: int) -> str:
    """Cut from the start, because the end of a section path is the most specific part."""
    return text if len(text) <= width else "..." + text[-(width - 3) :]


def format_results(results: Sequence[ScoredChunk]) -> str:
    """One line per chunk: final rank, source and section or page."""
    return "\n".join(
        f"{rank}. {result.chunk.source} | {_location(result)}"
        for rank, result in enumerate(results, start=1)
    )


def format_debug_table(results: Sequence[ScoredChunk]) -> str:
    """How each retrieval step placed each chunk. `-` means it has no rank or score there."""

    def value(result: ScoredChunk, key: str, spec: str) -> str:
        return format(result.ranks[key], spec) if key in result.ranks else "-"

    header = ["#", "source", "section or page", "dense", "sparse", "rrf", "rerank", "text"]
    rows = [header] + [
        [
            str(rank),
            result.chunk.source,
            _shorten_left(_location(result), MAX_LOCATION_CHARS),
            value(result, "dense", ".0f"),
            value(result, "sparse", ".0f"),
            value(result, "rrf", ".4f"),
            value(result, "rerank", ".4f"),
            # Newlines are collapsed so that each chunk stays on one line.
            " ".join(result.chunk.text.split())[:PREVIEW_CHARS],
        ]
        for rank, result in enumerate(results, start=1)
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    rows.insert(1, ["-" * width for width in widths])
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )


def _retrieve_only(config: Config, question: str, debug: bool) -> int:
    import openai

    from rag.ingest.index import CollectionNotFoundError
    from rag.retrieve.pipeline import Retriever

    if not question.strip():
        print("error: the question is empty", file=sys.stderr)
        return 1
    mode, strategy = config.retrieval.mode, config.chunking.strategy
    try:
        with Retriever(config) as retriever:
            result = retriever.retrieve(question, mode, strategy)
    # `OSError` and `RuntimeError` cover a reranker that can't be downloaded or run.
    except (ConfigError, CollectionNotFoundError, openai.OpenAIError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    reranker = "on" if config.retrieval.use_reranker else "off"
    print(f"mode: {mode} | strategy: {strategy} | reranker: {reranker}\n")
    if result.chunks:
        print((format_debug_table if debug else format_results)(result.chunks))
    else:
        print("No matching chunks.")
    print(f"\nconfidence: {result.confidence:.4f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = apply_overrides(
            load_config(),
            strategy=getattr(args, "strategy", None),
            mode=getattr(args, "mode", None),
            # Without the flag, the value in the config file stands.
            use_reranker=False if getattr(args, "no_rerank", False) else None,
        )
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    _setup_logging()
    if args.command == "ingest":
        return _ingest(config, reset=args.reset)
    if args.command == "ask" and args.retrieve_only:
        return _retrieve_only(config, args.question, debug=args.debug)

    print(yaml.safe_dump(config.to_dict(), sort_keys=False))
    print("not implemented yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
