"""What the API does, apart from HTTP: shared state, warm-up, listing and ingesting documents."""

import logging
import shutil
import threading
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import openai
from fastapi import HTTPException

from rag.config import STRATEGIES, Config, ConfigError
from rag.eval.judge import Judge
from rag.generate.llm import LLM
from rag.ingest.embed import Embedder
from rag.ingest.index import CollectionNotFoundError, open_client, open_collection, run_ingest
from rag.retrieve.pipeline import Retriever

logger = logging.getLogger(__name__)

UPLOAD_SUFFIXES = (".md", ".pdf")


@dataclass
class Services:
    """What the endpoints share, built once at startup."""

    config: Config
    retriever: Retriever
    llm: LLM
    # Made on the first `verify` request, so a service that never verifies needs no judge.
    judge: Judge | None = None
    # One ingest at a time: two would write the same collections and the same files.
    ingest_lock: threading.Lock = field(default_factory=threading.Lock)


def warm_up(retriever: Retriever, config: Config) -> None:
    """Build each existing strategy's BM25 index and load the reranker before the first request.

    Sparse mode embeds nothing, so this makes no API call. A strategy that was never
    ingested is skipped: `/v1/ask` reports it when someone asks for it.
    """
    for strategy in STRATEGIES:
        try:
            retriever.retrieve("warm up", "sparse", strategy, rerank=config.retrieval.use_reranker)
        except CollectionNotFoundError:
            logger.warning("Collection for strategy %r not ingested yet", strategy)


def list_documents(config: Config) -> dict:
    """Each indexed file with its chunk count in every strategy that has been ingested."""
    client = open_client(config.paths.chroma_dir)
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    indexed = []
    for strategy in STRATEGIES:
        try:
            collection = open_collection(client, strategy)
        except CollectionNotFoundError:
            continue
        indexed.append(strategy)
        per_source: dict[str, int] = defaultdict(int)
        for metadata in collection.get(include=["metadatas"])["metadatas"] or []:
            per_source[metadata["source"]] += 1
        for source, count in per_source.items():
            counts[source][strategy] = count
    return {
        "strategies": indexed,
        "documents": [{"source": source, "chunks": counts[source]} for source in sorted(counts)],
    }


def upload_name(filename: str | None) -> str:
    """The upload's own file name, or HTTP 415 if it is not a supported type.

    Only the name counts: a client must not choose a folder to write to.
    """
    name = PurePosixPath((filename or "").replace("\\", "/")).name
    if Path(name).suffix.lower() not in UPLOAD_SUFFIXES:
        raise HTTPException(
            415, f"only {' and '.join(UPLOAD_SUFFIXES)} files can be uploaded, not {name!r}"
        )
    return name


def ingest_upload(services: Services, name: str, content: BinaryIO) -> dict[str, dict]:
    """Save the file to the docs folder and index the folder in every strategy.

    If indexing fails, the folder is put back as it was: the new file is removed, or the
    file it replaced is restored.
    """
    docs_dir = services.config.paths.docs_dir
    docs_dir.mkdir(parents=True, exist_ok=True)
    target = docs_dir / name
    backup = target.with_name(target.name + ".bak")
    with services.ingest_lock:
        if target.exists():
            shutil.copy2(target, backup)
        try:
            with target.open("wb") as out:
                shutil.copyfileobj(content, out)
            return _index_all_strategies(services)
        except BaseException:
            if backup.exists():
                shutil.move(backup, target)
            else:
                target.unlink(missing_ok=True)
            raise
        finally:
            backup.unlink(missing_ok=True)


def _index_all_strategies(services: Services) -> dict[str, dict]:
    """Index the docs folder in every strategy, then make the retriever reload each one."""
    summaries = {}
    config = services.config
    try:
        with Embedder.from_config(config) as embedder:
            for strategy in STRATEGIES:
                strategy_config = replace(
                    config, chunking=replace(config.chunking, strategy=strategy)
                )
                summaries[strategy] = asdict(run_ingest(strategy_config, embedder))
                services.retriever.refresh(strategy)
    except (openai.OpenAIError, ConfigError) as error:
        raise HTTPException(502, f"indexing failed: {error}") from error
    except FileNotFoundError as error:
        raise HTTPException(500, str(error)) from error
    return summaries
