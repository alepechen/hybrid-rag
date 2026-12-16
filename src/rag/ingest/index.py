"""Chroma collection management, and the ingestion run that fills a collection.

Chroma is the only stored index, so a record must hold everything needed to rebuild its
`Chunk`. How chunks are written and how they are read back both live in this module.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from rag.config import Config
from rag.ingest.chunkers import chunk_document
from rag.ingest.dedup import deduplicate, near_deduplicate
from rag.ingest.embed import Embedder
from rag.ingest.loaders import load_documents
from rag.models import Chunk

# Chroma metadata cannot hold `None`, so these stand in for it.
NO_SECTION = ""
NO_PAGE = -1


class CollectionNotFoundError(Exception):
    """The collection to search has not been ingested yet."""


def collection_name(strategy: str) -> str:
    return f"chunks_{strategy}"


def open_client(chroma_dir: Path) -> ClientAPI:
    """Open the on-disk Chroma database, with usage telemetry turned off."""
    return chromadb.PersistentClient(
        path=str(chroma_dir), settings=Settings(anonymized_telemetry=False)
    )


def create_collection(client: ClientAPI, strategy: str, reset: bool = False) -> Collection:
    """Open the strategy's collection, creating it if needed. `reset` deletes it first."""
    name = collection_name(strategy)
    if reset:
        try:
            client.delete_collection(name)
        except NotFoundError:
            pass  # nothing to delete on a first run
    # We always pass our own embeddings. `None` stops Chroma attaching its default model.
    return client.get_or_create_collection(
        name, metadata={"hnsw:space": "cosine"}, embedding_function=None
    )


def open_collection(client: ClientAPI, strategy: str) -> Collection:
    """Open an existing collection for reading. Unlike `create_collection`, never creates one."""
    name = collection_name(strategy)
    try:
        return client.get_collection(name, embedding_function=None)
    except NotFoundError:
        raise CollectionNotFoundError(
            f"collection '{name}' not found. Run: rag ingest --strategy {strategy}"
        ) from None


def to_metadata(chunk: Chunk) -> dict[str, str | int]:
    return {
        "source": chunk.source,
        "section": NO_SECTION if chunk.section is None else chunk.section,
        "page": NO_PAGE if chunk.page is None else chunk.page,
        "chunk_index": chunk.chunk_index,
        "strategy": chunk.strategy,
        "char_count": len(chunk.text),
        "content_hash": chunk.content_hash,
    }


def to_chunk(chunk_id: str, document: str, metadata: Mapping[str, Any]) -> Chunk:
    """Rebuild a `Chunk` from one stored record. The reverse of `to_metadata`."""
    return Chunk(
        id=chunk_id,
        text=document,
        source=metadata["source"],
        section=None if metadata["section"] == NO_SECTION else metadata["section"],
        page=None if metadata["page"] == NO_PAGE else metadata["page"],
        chunk_index=metadata["chunk_index"],
        strategy=metadata["strategy"],
        content_hash=metadata["content_hash"],
    )


def upsert_chunks(
    client: ClientAPI,
    collection: Collection,
    chunks: Sequence[Chunk],
    embeddings: Sequence[list[float]],
) -> None:
    """Insert or update chunks, storing the raw text as the document.

    Records whose ID is not in `chunks` are left untouched. To remove leftovers from an
    earlier run, recreate the collection with `reset=True`.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(f"got {len(chunks)} chunks but {len(embeddings)} embeddings")
    # Chroma limits how many records one call may hold, and rejects an empty call.
    limit = client.get_max_batch_size()
    for start in range(0, len(chunks), limit):
        batch = chunks[start : start + limit]
        collection.upsert(
            ids=[chunk.id for chunk in batch],
            embeddings=list(embeddings[start : start + limit]),
            documents=[chunk.text for chunk in batch],
            metadatas=[to_metadata(chunk) for chunk in batch],
        )


@dataclass
class IngestSummary:
    """Counts from one ingestion run.

    Chunk lengths cover the indexed chunks (after dedup) and measure the raw text.
    """

    documents_loaded: int
    documents_skipped: int
    chunks_created: int
    duplicates_dropped: int
    near_duplicates_dropped: int
    average_chunk_length: float
    min_chunk_length: int
    max_chunk_length: int
    cache_hits: int
    cache_misses: int

    def format(self) -> str:
        rows = [
            ("documents loaded", self.documents_loaded),
            ("documents skipped", self.documents_skipped),
            ("chunks created", self.chunks_created),
            ("duplicates dropped", self.duplicates_dropped),
            ("near-duplicates dropped", self.near_duplicates_dropped),
            ("average chunk length", f"{self.average_chunk_length:.0f}"),
            ("minimum chunk length", self.min_chunk_length),
            ("maximum chunk length", self.max_chunk_length),
            ("cache hits", self.cache_hits),
            ("cache misses", self.cache_misses),
        ]
        return "\n".join(f"{label + ':':<25}{value}" for label, value in rows)


def run_ingest(config: Config, embedder: Embedder, reset: bool = False) -> IngestSummary:
    """Load, chunk, deduplicate, embed and index the corpus with the configured strategy.

    The collection is only touched after embedding succeeds, so a failed API call never
    leaves a reset collection empty.
    """
    strategy = config.chunking.strategy
    loaded = load_documents(config.paths.docs_dir)
    # Only the semantic chunker embeds while chunking. Its cache counts join the summary.
    sentence_embeddings = None
    if strategy == "semantic":
        from rag.ingest.semantic import CachedEmbeddings  # slow to import

        sentence_embeddings = CachedEmbeddings(embedder)
    chunks = [
        chunk
        for document in loaded.documents
        for chunk in chunk_document(document, config.chunking, sentence_embeddings)
    ]
    unique = deduplicate(chunks)
    embedded = embedder.embed([chunk.indexed_text for chunk in unique.kept])
    distinct = near_deduplicate(unique.kept, embedded.vectors, config.dedup.near_dup_threshold)

    client = open_client(config.paths.chroma_dir)
    collection = create_collection(client, strategy, reset=reset)
    upsert_chunks(client, collection, distinct.kept, distinct.vectors)

    lengths = [len(chunk.text) for chunk in distinct.kept]
    return IngestSummary(
        documents_loaded=len(loaded.documents),
        documents_skipped=len(loaded.skipped),
        chunks_created=len(chunks),
        duplicates_dropped=len(unique.dropped),
        near_duplicates_dropped=len(distinct.dropped),
        average_chunk_length=sum(lengths) / len(lengths) if lengths else 0.0,
        min_chunk_length=min(lengths, default=0),
        max_chunk_length=max(lengths, default=0),
        cache_hits=embedded.hits + (sentence_embeddings.hits if sentence_embeddings else 0),
        cache_misses=embedded.misses + (sentence_embeddings.misses if sentence_embeddings else 0),
    )
