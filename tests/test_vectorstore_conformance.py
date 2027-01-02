"""Cross-backend conformance tests for all SlimStack VectorStore implementations."""

from __future__ import annotations

import importlib.util
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from slimstack import InMemoryVectorStore, VectorRecord, VectorStore
from slimstack.vectorstores.base import SimilarityMetric

BACKENDS = ["memory", "chroma", "faiss", "qdrant"]


def _skip_if_missing(backend: str) -> None:
    pkg_map = {
        "chroma": "chromadb",
        "faiss": "faiss",
        "qdrant": "qdrant_client",
    }
    pkg = pkg_map.get(backend)
    if pkg and importlib.util.find_spec(pkg) is None:
        pytest.skip(f"Optional dependency {pkg!r} is not installed.")


@asynccontextmanager
async def _open_store(
    backend: str,
    tmp_path: Path,
    *,
    dimensions: int = 3,
    metric: SimilarityMetric = "cosine",
    name: str = "conf",
) -> AsyncIterator[VectorStore]:
    _skip_if_missing(backend)
    if backend == "memory":
        yield InMemoryVectorStore(dimensions=dimensions, metric=metric)
    elif backend == "chroma":
        from slimstack.vectorstores import ChromaVectorStore

        yield ChromaVectorStore(
            collection_name=name,
            path=tmp_path / f"chroma_{name}",
            dimensions=dimensions,
            metric=metric,
        )
    elif backend == "faiss":
        from slimstack.vectorstores import FAISSVectorStore

        yield FAISSVectorStore(dimensions=dimensions, metric=metric)
    elif backend == "qdrant":
        from slimstack.vectorstores import QdrantVectorStore

        async with QdrantVectorStore(
            collection_name=name,
            location=":memory:",
            dimensions=dimensions,
            metric=metric,
        ) as store:
            yield store
    else:
        raise ValueError(f"Unknown backend: {backend}")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_conformance_protocol_and_crud(backend: str, tmp_path: Path) -> None:
    async with _open_store(backend, tmp_path, dimensions=2, name="crud") as store:
        assert isinstance(store, VectorStore)
        assert await store.add([]) == []
        assert await store.get([]) == []
        assert await store.delete([]) == 0
        assert await store.search([1.0, 0.0]) == []

        r1 = VectorRecord(id="id-1", vector=[1.0, 0.0], text="one", metadata={"env": "prod", "n": 1})
        r2 = VectorRecord(vector=[0.0, 1.0], text="two", metadata={"env": "dev", "n": 2})
        ids = await store.add([r1, r2])
        assert ids == ["id-1", r2.id]

        # Upsert
        r1_new = VectorRecord(id="id-1", vector=[0.8, 0.6], text="one-v2", metadata={"env": "prod", "n": 3})
        assert await store.add([r1_new]) == ["id-1"]

        got = await store.get([r2.id, "missing", "id-1"])
        assert got[0] is not None and got[0].id == r2.id and got[0].text == "two"
        assert got[1] is None
        assert got[2] is not None and got[2].id == "id-1" and got[2].text == "one-v2"
        assert got[2].vector == pytest.approx(r1_new.vector, abs=1e-5)

        # Idempotent delete
        assert await store.delete(["id-1", "id-1", "missing"]) == 1
        assert await store.delete(["id-1"]) == 0
        assert await store.get(["id-1", r2.id]) == [None, got[0]]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_conformance_delete_by_filter(backend: str, tmp_path: Path) -> None:
    async with _open_store(backend, tmp_path, dimensions=2, name="del_flt") as store:
        with pytest.raises(ValueError):
            await store.delete()
        with pytest.raises(ValueError):
            await store.delete(filter={})
        assert await store.delete(filter={"source": "missing.md"}) == 0

        await store.add(
            [
                VectorRecord(id="a", vector=[1.0, 0.0], metadata={"source": "doc1.md", "n": 1}),
                VectorRecord(id="b", vector=[0.8, 0.6], metadata={"source": "doc1.md", "n": 2}),
                VectorRecord(id="c", vector=[0.0, 1.0], metadata={"source": "doc2.md", "n": 1}),
            ]
        )

        # Delete by ids + filter intersection
        assert await store.delete(["a", "c"], filter={"source": "doc1.md"}) == 1
        got = await store.get(["a", "b", "c"])
        assert got[0] is None and got[1] is not None and got[2] is not None

        # Delete by filter only
        assert await store.delete(filter={"source": "doc1.md"}) == 1
        assert await store.delete(filter={"source": "doc1.md"}) == 0
        got2 = await store.get(["a", "b", "c"])
        assert got2[0] is None and got2[1] is None and got2[2] is not None

        # Delete empty id list with valid filter returns 0
        assert await store.delete([], filter={"source": "doc2.md"}) == 0
        assert (await store.get(["c"]))[0] is not None


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_conformance_validation_and_filtering(backend: str, tmp_path: Path) -> None:
    async with _open_store(backend, tmp_path, dimensions=2, metric="cosine", name="val") as store:
        with pytest.raises(ValueError):
            await store.add([VectorRecord(id="bad", vector=[1.0, 2.0, 3.0])])
        with pytest.raises(ValueError):
            await store.search([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            await store.search([1.0, 0.0], k=0)

        await store.add(
            [
                VectorRecord(id="a", vector=[1.0, 0.0], metadata={"lang": "en", "tier": 1}),
                VectorRecord(id="b", vector=[0.8, 0.6], metadata={"lang": "en", "tier": 2}),
                VectorRecord(id="c", vector=[0.0, 1.0], metadata={"lang": "fr", "tier": 1}),
            ]
        )

        hits = await store.search([1.0, 0.0], k=2)
        assert [h.record.id for h in hits] == ["a", "b"]
        assert hits[0].score >= hits[1].score

        filtered = await store.search([1.0, 0.0], k=5, filter={"lang": "en", "tier": 2})
        assert [h.record.id for h in filtered] == ["b"]

        assert await store.search([1.0, 0.0], filter={"lang": "de"}) == []


@pytest.mark.parametrize("backend", ["chroma", "faiss", "qdrant"])
@pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
@pytest.mark.asyncio
async def test_conformance_numerical_parity_with_in_memory(
    backend: str,
    metric: SimilarityMetric,
    tmp_path: Path,
) -> None:
    records = [
        VectorRecord(id="a", vector=[1.0, 0.0, 0.0], text="a"),
        VectorRecord(id="b", vector=[0.8, 0.6, 0.0], text="b"),
        VectorRecord(id="c", vector=[0.0, 1.0, 0.0], text="c"),
    ]
    query = [0.9, 0.1, 0.0]

    mem = InMemoryVectorStore(dimensions=3, metric=metric)
    await mem.add(records)
    mem_hits = await mem.search(query, k=3)

    async with _open_store(backend, tmp_path, dimensions=3, metric=metric, name=f"p_{metric}") as store:
        await store.add(records)
        hits = await store.search(query, k=3)

        assert [h.record.id for h in hits] == [h.record.id for h in mem_hits]
        for mh, bh in zip(mem_hits, hits, strict=True):
            assert bh.score == pytest.approx(mh.score, abs=1e-4)


@pytest.mark.parametrize("backend", ["chroma", "faiss", "qdrant"])
@pytest.mark.asyncio
async def test_conformance_persistence_roundtrip(backend: str, tmp_path: Path) -> None:
    _skip_if_missing(backend)
    rec = VectorRecord(id="persist-1", vector=[1.0, 0.0], text="saved", metadata={"k": "v"})

    if backend == "chroma":
        from slimstack.vectorstores import ChromaVectorStore

        db_dir = tmp_path / "chroma_p"
        s1 = ChromaVectorStore(collection_name="persist_col", path=db_dir, dimensions=2)
        await s1.add([rec])
        s2 = ChromaVectorStore(collection_name="persist_col", path=db_dir, dimensions=2)
        assert (await s2.get(["persist-1"]))[0] == rec
    elif backend == "faiss":
        from slimstack.vectorstores import FAISSVectorStore

        db_dir = tmp_path / "faiss_p"
        s1 = FAISSVectorStore(dimensions=2)
        await s1.add([rec])
        s1.save(db_dir)
        s2 = FAISSVectorStore.load(db_dir)
        assert (await s2.get(["persist-1"]))[0] == rec
    elif backend == "qdrant":
        from slimstack.vectorstores import QdrantVectorStore

        db_dir = tmp_path / "qdrant_p"
        async with QdrantVectorStore(collection_name="p", path=db_dir, dimensions=2) as s1:
            await s1.add([rec])
        async with QdrantVectorStore(collection_name="p", path=db_dir, dimensions=2) as s2:
            assert (await s2.get(["persist-1"]))[0] == rec
