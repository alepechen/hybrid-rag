from types import SimpleNamespace

import pytest
from langchain_core.embeddings import Embeddings

from rag.config import ChunkingConfig
from rag.ingest.chunkers import chunk_document
from rag.ingest.embed import Embedder
from rag.ingest.semantic import CachedEmbeddings, protect_code_blocks, split_semantic
from rag.models import Document

CATS = "Cats purr softly. Cats sleep all day. Cats chase mice at night. Cats hate water."
ENGINES = "Engines burn fuel. Engines need oil often. Engines overheat in summer. Engines get loud."


class TopicEmbeddings(Embeddings):
    """Embeds text by counting topic words, so a topic change is a sharp jump."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [
            [text.lower().count("cat") + 0.01, text.lower().count("engine") + 0.01]
            for text in texts
        ]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def config(size: int = 400, min_chars: int = 20, percentile: float = 95) -> ChunkingConfig:
    return ChunkingConfig(
        strategy="semantic",
        chunk_size=size,
        chunk_overlap=20,
        semantic_breakpoint_percentile=percentile,
        semantic_min_chars=min_chars,
    )


def test_sharp_topic_change_starts_a_new_chunk() -> None:
    chunks = split_semantic(f"{CATS} {ENGINES}", config(), TopicEmbeddings(), sections=False)

    assert len(chunks) == 2
    assert chunks[0][0].startswith("Cats purr") and "Engines" not in chunks[0][0]
    assert chunks[1][0].startswith("Engines burn") and "Cats" not in chunks[1][0]


def test_chunks_are_not_shorter_than_the_minimum_unless_alone() -> None:
    pair = "Cats purr softly. Cats sleep all day. Engines burn fuel. Engines need oil often."
    text = " ".join([pair] * 4)

    # A low percentile puts a breakpoint at most topic changes, giving many short chunks.
    unmerged = split_semantic(text, config(400, 0, 50), TopicEmbeddings(), sections=False)
    chunks = split_semantic(text, config(400, 70, 50), TopicEmbeddings(), sections=False)

    assert min(len(chunk) for chunk, _ in unmerged) < 70  # the minimum has something to do
    assert len(chunks) > 1
    assert all(len(chunk) >= 70 for chunk, _ in chunks)
    only = split_semantic("Short one.", config(min_chars=70), TopicEmbeddings(), sections=False)
    assert [chunk for chunk, _ in only] == ["Short one."]


def test_short_last_chunk_joins_the_previous_one() -> None:
    text = f"{CATS} {ENGINES} Engines stop."

    chunks = split_semantic(text, config(min_chars=60), TopicEmbeddings(), sections=False)

    assert chunks[-1][0].endswith("Engines stop.")
    assert all(len(chunk) >= 60 for chunk, _ in chunks)


def test_no_chunk_is_longer_than_chunk_size() -> None:
    text = " ".join(f"Cats like thing number {n} very much." for n in range(40))

    chunks = split_semantic(text, config(size=200), TopicEmbeddings(), sections=False)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk, _ in chunks)


def test_fenced_code_block_with_periods_is_never_split() -> None:
    code = "```python\nx = a.b. c.d.\nprint('Done. Really. Yes.')\n```"
    text = f"{CATS}\n\n{code}\n\n{ENGINES}"

    chunks = [chunk for chunk, _ in split_semantic(text, config(), TopicEmbeddings(), False)]

    assert sum(code in chunk for chunk in chunks) == 1
    assert not any("print(" in chunk and code not in chunk for chunk in chunks)


def test_chunks_keep_newlines_and_indentation() -> None:
    text = "Cats purr.\n\n    indented line. Still cats.\n\nCats sleep."

    chunks = split_semantic(text, config(min_chars=100), TopicEmbeddings(), sections=False)

    assert [chunk for chunk, _ in chunks] == [text]


def test_protect_code_blocks_round_trips_and_handles_unclosed_fences() -> None:
    text = "Intro.\n```sh\nls\n```\nMiddle.\n~~~\nopen block"

    protected = protect_code_blocks(text)

    assert "```" not in protected.text and "~~~" not in protected.text
    assert protected.text.count("CODEBLOCK") == 2
    assert protected.restore(protected.text) == text


def test_placeholder_does_not_clash_with_text_that_looks_like_one() -> None:
    text = "CODEBLOCK0 is a word.\n```\ncode\n```"

    protected = protect_code_blocks(text)

    assert protected.restore(protected.text) == text


def test_markdown_sections_come_from_the_header_before_each_chunk() -> None:
    text = f"# Pets\n\n## Cats\n\n{CATS}\n\n# Machines\n\n{ENGINES}"
    document = Document("a.md", text, pages=None)

    chunks = chunk_document(document, config(), TopicEmbeddings())

    assert [chunk.section for chunk in chunks] == ["Pets > Cats", "Machines"]
    assert chunks[0].id == "semantic:a.md:0"
    assert chunks[0].strategy == "semantic"


def test_header_like_lines_inside_code_blocks_are_not_sections() -> None:
    text = f"# Real\n\n{CATS}\n\n```sh\n# not a header\n```\n\n{ENGINES}"
    document = Document("a.md", text, pages=None)

    chunks = chunk_document(document, config(), TopicEmbeddings())

    assert {chunk.section for chunk in chunks} == {"Real"}


def test_pdf_pages_keep_their_page_number() -> None:
    pages = [CATS, "", ENGINES]
    document = Document("m.pdf", "\n\n".join(pages), pages=pages)

    chunks = chunk_document(document, config(), TopicEmbeddings())

    assert [(chunk.page, chunk.section) for chunk in chunks] == [(1, None), (3, None)]


def test_semantic_strategy_needs_embeddings() -> None:
    with pytest.raises(ValueError, match="embeddings"):
        chunk_document(Document("a.md", CATS, pages=None), config())


def test_empty_document_has_no_chunks() -> None:
    assert chunk_document(Document("a.md", "  \n", pages=None), config(), TopicEmbeddings()) == []


class CountingClient:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.embeddings = self

    def create(self, model: str, input: list[str]):
        self.sent += input
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=i, embedding=[1.0, float(len(t))])
                for i, t in enumerate(input)
            ]
        )


def test_cached_embeddings_serve_repeated_text_without_calling_the_client(tmp_path) -> None:
    client = CountingClient()
    with Embedder("m", 100, tmp_path, lambda: client) as embedder:
        embeddings = CachedEmbeddings(embedder)

        first = embeddings.embed_documents(["one", "two"])
        again = embeddings.embed_documents(["two", "one"])
        query = embeddings.embed_query("one")

    assert client.sent == ["one", "two"]
    assert again == [first[1], first[0]]
    assert query == first[0]
    assert (embeddings.hits, embeddings.misses) == (3, 2)
