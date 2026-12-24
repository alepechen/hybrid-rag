"""A stand-in for the remote embeddings client: deterministic vectors, and a record of calls."""

from langchain_core.embeddings import Embeddings


def vector_for(text: str) -> list[float]:
    return [float(len(text)), sum(map(ord, text)) / 7]


class FakeRemote(Embeddings):
    """Embeds with `vector_for`, or the `vectors` given. `batches` holds one list per call.

    `failures` lists exceptions to raise on the call with that (1-based) number.
    """

    def __init__(
        self,
        vectors: dict[str, list[float]] | None = None,
        failures: dict[int, Exception] | None = None,
    ) -> None:
        self.vectors = vectors
        self.failures = failures or {}
        self.batches: list[list[str]] = []

    @property
    def sent(self) -> list[str]:
        return [text for batch in self.batches for text in batch]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        if error := self.failures.get(len(self.batches)):
            raise error
        return [self.vectors[t] if self.vectors else vector_for(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
