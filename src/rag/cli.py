"""Command-line interface: `rag ingest | ask | eval`."""

import argparse
import logging
import sys
from collections.abc import Sequence

import yaml

from rag.config import MODES, STRATEGIES, Config, ConfigError, apply_overrides, load_config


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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = apply_overrides(
            load_config(),
            strategy=getattr(args, "strategy", None),
            mode=getattr(args, "mode", None),
        )
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    _setup_logging()
    if args.command == "ingest":
        return _ingest(config, reset=args.reset)

    print(yaml.safe_dump(config.to_dict(), sort_keys=False))
    print("not implemented yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
