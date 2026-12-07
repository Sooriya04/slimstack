"""Tests for SlimStack Retrieval orchestration."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from slimstack import (
    Chunk,
    Document,
    EmbeddingError,
    InMemoryVectorStore,
    Retrieval,
    RetrievedChunk,
    VectorStoreError,
)


class _FakeEmbedder:
    def __init__(self, dims: int | None = 2, *, fail: bool = False) -> None:
        self._dims = dims
        self._fail = fail
        self.embed_docs_calls: list[list[str]] = []

    @property
    def dimensions(self) -> int | None:
        return self._dims

    async def embed_query(self, text: str) -> list[float]:
        if self._fail:
            raise EmbeddingError("embed_query failed", status_code=500)
        return [1.0, 0.0] if "alpha" in text else [0.0, 1.0]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self._fail:
            raise EmbeddingError("embed_documents failed", status_code=500)
        self.embed_docs_calls.append(list(texts))
        return [[1.0, 0.0] if "alpha" in t else [0.0, 1.0] for t in texts]


def test_init_validation() -> None:
    emb = _FakeEmbedder(dims=3)
    store = InMemoryVectorStore(dimensions=2)
    with pytest.raises(ValueError, match="do not match"):
        Retrieval(emb, store)

    with pytest.raises(TypeError, match="Embedder"):
        Retrieval("not-an-embedder", store)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="VectorStore"):
        Retrieval(emb, "not-a-store")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_ingest_and_search_documents_and_chunks() -> None:
    emb = _FakeEmbedder(dims=2)
    store = InMemoryVectorStore(dimensions=2)
    retrieval = Retrieval(emb, store)

    assert await retrieval.ingest([]) == []

    doc = Document(id="d1", content="alpha doc", metadata={"source": "a.txt"})
    chunk_pre = Chunk(
        id="c1",
        doc_id="d1",
        content="beta chunk",
        metadata={"source": "b.txt"},
        embedding=[0.0, 1.0],
    )
    ids = await retrieval.ingest([doc, chunk_pre])
    assert ids == ["d1", "c1"]
    # Only doc should be embedded; chunk_pre already had an embedding
    assert emb.embed_docs_calls == [["alpha doc"]]

    hits = await retrieval.search("alpha", k=2)
    assert len(hits) == 2
    assert isinstance(hits[0], RetrievedChunk)
    assert hits[0].id == "d1"
    assert hits[0].content == "alpha doc"
    assert hits[0].metadata == {"source": "a.txt"}
    assert hits[0].score > hits[1].score

    filtered = await retrieval.search("alpha", k=5, filter={"source": "b.txt"})
    assert [h.id for h in filtered] == ["c1"]


@pytest.mark.asyncio
async def test_validation_and_error_propagation() -> None:
    emb = _FakeEmbedder(dims=2)
    store = InMemoryVectorStore(dimensions=2)
    retrieval = Retrieval(emb, store)

    with pytest.raises(TypeError, match="Document or Chunk"):
        await retrieval.ingest(["raw string"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="whitespace-only"):
        await retrieval.ingest([Document(content="   ")])
    with pytest.raises(ValueError, match="non-empty string"):
        await retrieval.search("   ")
    with pytest.raises(ValueError, match="positive integer"):
        await retrieval.search("alpha", k=0)

    failing = Retrieval(_FakeEmbedder(dims=2, fail=True), store)
    with pytest.raises(EmbeddingError, match="embed_documents failed"):
        await failing.ingest([Document(content="hello")])
    with pytest.raises(EmbeddingError, match="embed_query failed"):
        await failing.search("hello")

    class _BrokenStore(InMemoryVectorStore):
        async def add(self, records):  # type: ignore[override]
            raise VectorStoreError("store down")

        async def search(self, query_vector, *, k=5, filter=None):  # type: ignore[override]
            raise VectorStoreError("search down")

    with pytest.raises(VectorStoreError, match="store down"):
        await Retrieval(emb, _BrokenStore(dimensions=2)).ingest([Document(content="hello")])
    with pytest.raises(VectorStoreError, match="search down"):
        await Retrieval(emb, _BrokenStore(dimensions=2)).search("hello")


@pytest.mark.asyncio
async def test_score_threshold_and_k_validation() -> None:
    emb = _FakeEmbedder(dims=2)
    store = InMemoryVectorStore(dimensions=2, metric="cosine")
    retrieval = Retrieval(emb, store)

    await retrieval.ingest(
        [
            Document(id="exact", content="alpha exact"),
            Document(id="ortho", content="beta ortho"),
        ]
    )

    # Omitted -> returns both
    assert len(await retrieval.search("alpha", k=2)) == 2
    # Included -> filters out 0.0 orthogonal hit
    hits = await retrieval.search("alpha", k=2, score_threshold=0.5)
    assert [h.id for h in hits] == ["exact"]
    # Boundary score (1.0)
    assert [h.id for h in await retrieval.search("alpha", k=2, score_threshold=1.0)] == ["exact"]
    # No matching results
    assert await retrieval.search("alpha", k=2, score_threshold=1.1) == []

    # Euclidean negative score threshold
    l2_store = InMemoryVectorStore(dimensions=2, metric="euclidean")
    l2_ret = Retrieval(emb, l2_store)
    await l2_ret.ingest([Document(id="exact", content="alpha exact"), Document(id="far", content="beta far")])
    l2_hits = await l2_ret.search("alpha", k=2, score_threshold=-0.5)
    assert [h.id for h in l2_hits] == ["exact"]

    # Invalid k and score_threshold
    for bad_k in (True, 1.5, "2", 0, -1):
        with pytest.raises(ValueError, match="positive integer"):
            await retrieval.search("alpha", k=bad_k)  # type: ignore[arg-type]

    for bad_thresh in (True, "0.5", float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="score_threshold"):
            await retrieval.search("alpha", score_threshold=bad_thresh)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_interleaved_mixed_batch_and_retrieved_chunk_immutability() -> None:
    emb = _FakeEmbedder(dims=2)
    store = InMemoryVectorStore(dimensions=2)
    retrieval = Retrieval(emb, store)

    d1 = Document(id="d1", content="alpha first")
    c_pre = Chunk(id="c_pre", doc_id="d1", content="precomputed", embedding=[0.5, 0.5])
    d2 = Document(id="d2", content="beta second")

    ids = await retrieval.ingest([d1, c_pre, d2])
    assert ids == ["d1", "c_pre", "d2"]
    assert emb.embed_docs_calls == [["alpha first", "beta second"]]

    stored = await store.get(["d1", "c_pre", "d2"])
    assert stored[0] is not None and stored[0].vector == [1.0, 0.0]
    assert stored[1] is not None and stored[1].vector == [0.5, 0.5]
    assert stored[2] is not None and stored[2].vector == [0.0, 1.0]

    meta = {"k": "v"}
    rc = RetrievedChunk(id="r1", content="hi", score=0.9, metadata=meta)
    meta["k"] = "mutated"
    assert rc.metadata == {"k": "v"}
    with pytest.raises(ValidationError):
        rc.score = 0.1  # type: ignore[misc]
