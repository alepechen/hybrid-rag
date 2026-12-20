"""Command-line interface: `rag ingest | ask | eval`."""

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from rag import tracing
from rag.config import MODES, STRATEGIES, Config, ConfigError, apply_overrides, load_config
from rag.models import Answer, ScoredChunk
from rag.serialize import answer_to_dict

if TYPE_CHECKING:
    from rag.retrieve.pipeline import Retriever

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
    ask.add_argument(
        "--no-rerank",
        action="store_true",
        help="skip the cross-encoder reranker; there is then no retrieval confidence",
    )
    ask.add_argument(
        "--retrieve-only", action="store_true", help="show the retrieved chunks; no LLM call"
    )
    ask.add_argument("--debug", action="store_true", help="show retrieval details")
    ask.add_argument("--json", action="store_true", help="print the answer as JSON")
    ask.add_argument(
        "--verify",
        action="store_true",
        help="have the judge model check each citation; unsupported ones become warnings",
    )

    evaluate = commands.add_parser("eval", help="run the evaluation")
    evaluate.add_argument(
        "--validate",
        action="store_true",
        help="check eval/questions.yaml and eval/golden.yaml against the documents",
    )
    evaluate.add_argument(
        "--retrieval-only",
        action="store_true",
        help="skip the end-to-end pass, or with --suite the answers and judge (no LLM calls)",
    )
    evaluate.add_argument(
        "--suite", choices=["golden"], help="run the golden set with the judge (many LLM calls)"
    )
    evaluate.add_argument(
        "--split", choices=["dev", "test"], help="run --suite on one split of the golden set"
    )
    evaluate.add_argument(
        "--sweep",
        action="store_true",
        help="try retrieval settings on the dev split and recommend the best (no LLM calls)",
    )
    evaluate.add_argument(
        "--diagnose",
        action="store_true",
        help="show where each dev question's evidence was lost in retrieval (no LLM calls)",
    )
    evaluate.add_argument("--strategy", choices=STRATEGIES, help="chunking strategy for --suite")
    evaluate.add_argument("--mode", choices=MODES, help="retrieval mode for --suite")
    evaluate.add_argument(
        "--label", action="store_true", help="score generated answers by hand, to check the judge"
    )
    evaluate.add_argument(
        "--judge-agreement",
        action="store_true",
        help="compare the judge's correctness scores with the labels from --label",
    )
    return parser


def _setup_logging() -> None:
    """Show this package's progress messages, but only warnings from libraries."""
    logging.basicConfig(format="%(message)s", level=logging.WARNING)
    logging.getLogger("rag").setLevel(logging.INFO)


def _ingest(config: Config, reset: bool) -> int:
    # Imported here so that `rag --help` does not wait for the heavy libraries to load.
    import sqlite3

    import openai
    from chromadb.errors import ChromaError

    from rag.ingest.embed import Embedder
    from rag.ingest.index import collection_name, run_ingest

    strategy = config.chunking.strategy
    try:
        with Embedder.from_config(config) as embedder:
            summary = run_ingest(config, embedder, reset=reset)
    # `OpenAIError` also covers `EmbeddingError`, a reply with missing or malformed vectors.
    # `sqlite3.Error` is the embedding cache, e.g. locked by another process for too long.
    except (
        ConfigError,
        FileNotFoundError,
        openai.OpenAIError,
        sqlite3.Error,
        ChromaError,
    ) as error:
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


def format_answer(result: Answer) -> str:
    """The answer, its warnings, the cited sources, the other retrieved ones and the confidence.

    Sources keep their `[n]` from the prompt. A refusal cites nothing, so its sources
    (places to check) are all listed under `Sources:`.
    """
    if result.refusal is not None:
        return _format_refusal(result)
    numbered = list(enumerate(result.sources, start=1))
    if result.status == "answered":
        cited = [(n, s) for n, s in numbered if n in result.citations]
        other = [(n, s) for n, s in numbered if n not in result.citations]
    else:
        cited, other = numbered, []
    lines = [result.text, ""]
    lines += [f"warning: {warning}" for warning in result.warnings]
    lines += ["Sources:", *([_source_line(n, s) for n, s in cited] or ["(none)"])]
    if other:
        lines += ["", "Also retrieved:", *(_source_line(n, s) for n, s in other)]
    confidence = f"confidence: {result.confidence:.2f}"
    parts = result.confidence_breakdown
    if "composite" in parts:
        retrieval = f"{parts['retrieval']:.2f}" if "retrieval" in parts else "n/a"
        confidence += (
            f" (retrieval {retrieval}, citations {parts['citation_coverage']:.2f}, "
            f"completeness {parts['completeness']:.2f})"
        )
    return "\n".join([*lines, "", confidence])


def _format_refusal(result: Answer) -> str:
    """The refusal, then what was found, what is missing and where to look.

    Empty lists are left out. A file to check is shown with each place in it that was
    retrieved, or alone if none was.
    """
    assert result.refusal is not None
    lines = [result.text, ""]
    for title, key in (("Found", "found"), ("Missing", "missing")):
        if result.refusal[key]:
            lines += [f"{title}:", *(f"- {item}" for item in result.refusal[key])]
    if result.refusal["check_manually"]:
        lines.append("Check manually:")
        for name in result.refusal["check_manually"]:
            places = [_place(source) for source in result.sources if source.chunk.source == name]
            lines += [f"- {place}" for place in dict.fromkeys(places)] or [f"- {name}"]
    lines += ["", f"confidence: {result.confidence:.2f}"]
    return "\n".join(lines)


def _source_line(number: int, result: ScoredChunk) -> str:
    """`[n] source › section (p. N)`, leaving out what the chunk doesn't have."""
    return f"[{number}] {_place(result)}"


def _place(result: ScoredChunk) -> str:
    """`source › section (p. N)`, leaving out what the chunk doesn't have."""
    line = result.chunk.source
    if result.chunk.section:
        line += f" › {result.chunk.section}"
    if result.chunk.page is not None:
        line += f" (p. {result.chunk.page})"
    return line


def _ask(
    config: Config,
    question: str,
    retrieve_only: bool,
    debug: bool,
    verify: bool = False,
    as_json: bool = False,
) -> int:
    import openai

    from rag.eval.judge import Judge, JudgeError, verify_citations
    from rag.generate.answer import answer
    from rag.generate.llm import LLM, LLMError
    from rag.ingest.index import CollectionNotFoundError
    from rag.retrieve.pipeline import Retriever

    if not question.strip():
        print("error: the question is empty", file=sys.stderr)
        return 1
    if as_json and retrieve_only:
        print(
            "error: --json prints an answer, so it can't be used with --retrieve-only",
            file=sys.stderr,
        )
        return 1
    try:
        with Retriever(config) as retriever:
            if retrieve_only:
                _print_retrieval(config, retriever, question, debug)
                _print_trace_url(debug)
            else:
                result = answer(question, config, retriever, LLM.from_config(config))
                if verify:
                    verify_citations(result, Judge.from_config(config))
                if as_json:
                    print(json.dumps(answer_to_dict(result, tracing.current_trace_id()), indent=2))
                else:
                    if debug and result.sources:
                        print(format_debug_table(result.sources), end="\n\n")
                    print(format_answer(result))
                    _print_trace_url(debug)
    # `OSError` and `RuntimeError` cover a reranker that can't be downloaded or run.
    except (
        ConfigError,
        CollectionNotFoundError,
        LLMError,
        JudgeError,
        openai.OpenAIError,
        OSError,
        RuntimeError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _print_trace_url(debug: bool) -> None:
    """With `--debug` and tracing on, print where to find this run's trace."""
    if debug and (url := tracing.trace_url()):
        print(f"\ntrace: {url}")


def _eval(config: Config, validate_only: bool, retrieval_only: bool) -> int:
    import openai

    from rag.eval.questions import golden_problems, load_questions, validate_questions
    from rag.eval.runner import run_end_to_end, run_matrix, write_results
    from rag.generate.answer import answer
    from rag.generate.llm import LLM, LLMError
    from rag.ingest.index import CollectionNotFoundError
    from rag.retrieve.pipeline import Retriever

    eval_dir = config.paths.docs_dir.parent.parent / "eval"
    path = eval_dir / "questions.yaml"
    problems = validate_questions(path, config.paths.docs_dir)
    files = [path]
    golden = eval_dir / "golden.yaml"
    if validate_only and golden.is_file():
        files.append(golden)
        problems += golden_problems(golden, path, config.paths.docs_dir)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems or validate_only:
        names = " and ".join(str(file) for file in files)
        print(f"{names}: {len(problems)} problem(s)" if problems else f"{names}: valid")
        return 1 if problems else 0
    questions = load_questions(path)
    if not questions:
        print(f"error: {path} has no questions", file=sys.stderr)
        return 1
    started = datetime.now()
    # The run ID names the result files and groups the run's traces as one Langfuse session.
    tracing.set_run("eval", session_id=started.strftime("%Y%m%d-%H%M%S"))

    def progress(message: str) -> None:
        print(f"  {message}", file=sys.stderr)

    try:
        with Retriever(config) as retriever:
            print("Retrieval matrix:", file=sys.stderr)
            runs = run_matrix(retriever, questions, progress)
            rows = None
            if not retrieval_only:
                print("End to end:", file=sys.stderr)
                llm = LLM.from_config(config)
                rows = run_end_to_end(
                    config,
                    questions,
                    lambda question: answer(question, config, retriever, llm),
                    progress,
                )
    except (
        ConfigError,
        CollectionNotFoundError,
        LLMError,
        openai.OpenAIError,
        OSError,
        RuntimeError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    saved, markdown = write_results(eval_dir / "results", runs, rows, config, now=started)
    print(markdown)
    print(f"Saved {saved} and its .json", file=sys.stderr)
    return 0


def _golden_action_problem(args: argparse.Namespace) -> str | None:
    """Why the golden-set flags can't be combined as given, or `None` if they can."""
    actions = [
        name
        for name in ("suite", "label", "judge_agreement", "sweep", "diagnose")
        if getattr(args, name)
    ]
    if len(actions) > 1:
        return "choose one of --suite, --label, --judge-agreement, --sweep, --diagnose"
    if (args.sweep or args.diagnose) and args.split == "test":
        return "--sweep and --diagnose use only the dev split"
    if args.split and not (args.suite or args.sweep or args.diagnose):  # dev tools use dev only
        return "--split works with --suite (and dev with --sweep or --diagnose)"
    if args.retrieval_only and (args.label or args.judge_agreement):
        return "--retrieval-only doesn't apply to --label or --judge-agreement"
    return None


def _eval_golden(config: Config, args: argparse.Namespace) -> int:
    """`rag eval --suite golden | --label | --judge-agreement | --sweep | --diagnose`."""
    import openai

    from rag.eval.judge import Judge, JudgeError
    from rag.eval.labels import (
        MIN_EXACT_AGREEMENT,
        collect_labels,
        judge_agreement,
        load_labels,
        pick_for_labelling,
    )
    from rag.eval.questions import golden_problems, load_questions
    from rag.eval.suite import (
        RecordingRetriever,
        TimedLLM,
        render_gaps,
        render_suite,
        render_timings,
        run_retrieval_suite,
        run_suite,
        warm_up,
        write_suite,
    )
    from rag.generate.answer import answer
    from rag.generate.llm import LLM, LLMError
    from rag.ingest.index import CollectionNotFoundError
    from rag.retrieve.pipeline import Retriever

    if problem := _golden_action_problem(args):
        print(f"error: {problem}", file=sys.stderr)
        return 1
    eval_dir = config.paths.docs_dir.parent.parent / "eval"
    golden, labels_path = eval_dir / "golden.yaml", eval_dir / "human_labels.yaml"
    problems = golden_problems(golden, eval_dir / "questions.yaml", config.paths.docs_dir)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        return 1
    questions = load_questions(golden, golden=True)
    split = "dev" if args.sweep or args.diagnose else args.split
    if split:
        questions = [q for q in questions if q.split == split]
        if not questions:
            print(f"error: {golden} has no {split} questions", file=sys.stderr)
            return 1
    started = datetime.now()

    def progress(message: str) -> None:
        print(f"  {message}", file=sys.stderr)

    if args.sweep or args.diagnose:
        return _eval_dev_tools(config, args, questions, eval_dir, started, progress)
    strategy, mode = config.chunking.strategy, config.retrieval.mode
    try:
        if args.judge_agreement:
            labels = load_labels(labels_path)
            if not labels:
                print(f"error: no labels in {labels_path}; run `rag eval --label`", file=sys.stderr)
                return 1
            exact, count = judge_agreement(labels, questions, Judge.from_config(config))
            print(f"The judge matches your score on {exact:.0%} of {count} answers.")
            if exact < MIN_EXACT_AGREEMENT:
                print(f"Below {MIN_EXACT_AGREEMENT:.0%}: don't report judge scores yet.")
            return 0
        if args.suite and args.retrieval_only:
            tracing.set_run("eval", session_id=started.strftime("%Y%m%d-%H%M%S"))
            with Retriever(config) as retriever:
                warm_up(retriever, questions[0].question, strategy, mode)
                rows = run_retrieval_suite(questions, retriever, mode, strategy, progress)
            print(render_suite(rows, config, split))
            print(render_timings(rows, questions_cached=True))
            saved = write_suite(eval_dir / "results", rows, config, now=started, split=split)
            print(f"Saved {saved}", file=sys.stderr)
            return 0
        # The full suite times real embedding calls, so it skips the question cache.
        with Retriever(config, cache_questions=not args.suite) as retriever:
            recorder = RecordingRetriever(retriever)
            llm = LLM.from_config(config)
            if args.label:
                chosen = pick_for_labelling(questions)
                added = collect_labels(
                    labels_path,
                    chosen,
                    lambda question: answer(question, config, recorder, llm).text,
                )
                print(f"Saved {added} new label(s) to {labels_path}")
                return 0
            tracing.set_run("eval", session_id=started.strftime("%Y%m%d-%H%M%S"))
            warm_up(retriever, questions[0].question, strategy, mode)
            timed = TimedLLM(llm)
            rows = run_suite(
                questions,
                recorder,
                lambda question: answer(question, config, recorder, timed),
                Judge.from_config(config),
                progress,
                llm=timed,
            )
    except (
        ConfigError,
        CollectionNotFoundError,
        LLMError,
        JudgeError,
        openai.OpenAIError,
        OSError,
        RuntimeError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(render_suite(rows, config, split))
    print(render_gaps(rows))
    print(render_timings(rows, questions_cached=False))
    saved = write_suite(eval_dir / "results", rows, config, now=started, split=split)
    print(f"Saved {saved}", file=sys.stderr)
    return 0


def _eval_dev_tools(
    config: Config,
    args: argparse.Namespace,
    questions: list,
    eval_dir: Path,
    started: datetime,
    progress: Callable[[str], None],
) -> int:
    """`rag eval --sweep` or `--diagnose`: retrieval only, on the dev questions given."""
    import openai

    from rag.eval.diagnose import render_diagnose, run_diagnose
    from rag.eval.suite import warm_up
    from rag.eval.sweep import render_sweep, run_sweep, write_sweep
    from rag.ingest.index import CollectionNotFoundError
    from rag.retrieve.pipeline import Retriever
    from rag.retrieve.rerank import loaded_precision

    strategy = config.chunking.strategy
    try:
        if args.diagnose:
            with Retriever(config) as retriever:
                rows = run_diagnose(questions, retriever, strategy, config.retrieval, progress)
            print(render_diagnose(rows, config.retrieval))
            return 0
        # Each pair is reranked once, however many rows reuse it. One thread only.
        with Retriever(config, rerank_cache={}) as retriever:
            print("Warming up the reranker and BM25", file=sys.stderr)
            warm_up(retriever, questions[0].question, strategy)
            precision = loaded_precision(config.reranker.model, config.reranker.revision)
            report = run_sweep(questions, retriever, strategy, config.retrieval, progress)
            if (after := loaded_precision(config.reranker.model, config.reranker.revision)) != (
                precision
            ):
                precision = f"{precision}, then {after} (rows mixed precisions; re-run the sweep)"
    except (
        ConfigError,
        CollectionNotFoundError,
        ValueError,
        openai.OpenAIError,
        OSError,
        RuntimeError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    markdown = render_sweep(report, strategy, precision)
    print(markdown)
    print(f"Saved {write_sweep(eval_dir / 'results', markdown, now=started)}", file=sys.stderr)
    return 0


def _print_retrieval(config: Config, retriever: "Retriever", question: str, debug: bool) -> None:
    mode, strategy = config.retrieval.mode, config.chunking.strategy
    result = retriever.retrieve(question, mode, strategy)

    reranker = "on" if config.retrieval.use_reranker else "off"
    print(f"mode: {mode} | strategy: {strategy} | reranker: {reranker}\n")
    if result.chunks:
        print((format_debug_table if debug else format_results)(result.chunks))
    else:
        print("No matching chunks.")
    if result.confidence is None:
        print("\nconfidence: n/a (the reranker is off, and it is what scores confidence)")
    else:
        print(f"\nconfidence: {result.confidence:.4f}")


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
        tracing.configure(config)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    _setup_logging()
    try:
        if args.command == "ingest":
            return _ingest(config, reset=args.reset)
        if args.command == "ask":
            return _ask(
                config,
                args.question,
                retrieve_only=args.retrieve_only,
                debug=args.debug,
                verify=args.verify,
                as_json=args.json,
            )
        if args.command == "eval" and (
            args.suite
            or args.label
            or args.judge_agreement
            or args.sweep
            or args.diagnose
            or args.split  # rejected there: --split needs --suite
        ):
            return _eval_golden(config, args)
        if args.command == "eval":
            return _eval(config, validate_only=args.validate, retrieval_only=args.retrieval_only)
    finally:
        tracing.flush()

    print(yaml.safe_dump(config.to_dict(), sort_keys=False))
    print("not implemented yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
