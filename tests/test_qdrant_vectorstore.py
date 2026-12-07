"""Tests for QdrantVectorStore adapter."""

from __future__ import annotations

import asyncio
import builtins
import sys
from pathlib import Path
from typing import Any

import pytest

qdrant_client = pytest.importorskip("qdrant_client")
from qdrant_client import AsyncQdrantClient  # noqa: E402

from slimstack import InMemoryVectorStore, VectorRecord, VectorStore, VectorStoreError  # noqa: E402
from slimstack.vectorstores import QdrantVectorStore  # noqa: E402


def test_optional_dependency_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "qdrant_client":
            raise ImportError("No module named 'qdrant_client'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "qdrant_client", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match="uv add --optional qdrant qdrant-client"):
        QdrantVectorStore()


def test_init_validation_and_protocol() -> None:
    store = QdrantVectorStore(location=":memory:")
    assert isinstance(store, VectorStore)
    assert store.dimensions is None
    assert store.metric == "cosine"

    with pytest.raises(ValueError, match="collection_name"):
        QdrantVectorStore(collection_name="")
    with pytest.raises(ValueError, match="dimensions"):
        QdrantVectorStore(dimensions=0)
    with pytest.raises(ValueError, match="Unsupported metric"):
        QdrantVectorStore(metric="manhattan")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Cannot pass 'client'"):
        QdrantVectorStore(client=object(), location=":memory:")
    with pytest.raises(ValueError, match="Cannot pass 'path'"):
        QdrantVectorStore(path="/tmp/x", url="http://localhost:6333")


@pytest.mark.asyncio
async def test_add_upsert_arbitrary_ids_get_and_delete() -> None:
    async with QdrantVectorStore(location=":memory:") as store:
        assert await store.add([]) == []
        assert await store.get([]) == []
        assert await store.delete([]) == 0

        r_uuid = VectorRecord(vector=[1.0, 0.0], text="uuidv7", metadata={"tag": "u"})
        r_str = VectorRecord(id="doc:alpha", vector=[0.0, 1.0], text="alpha", metadata={"tag": "a"})
        ids = await store.add([r_uuid, r_str])
        assert ids == [r_uuid.id, "doc:alpha"]
        assert store.dimensions == 2

        # Upsert
        r_str_new = VectorRecord(id="doc:alpha", vector=[0.8, 0.6], text="alpha-v2", metadata={"tag": "a2"})
        await store.add([r_str_new])

        got = await store.get(["doc:alpha", "missing", r_uuid.id])
        assert got[0] is not None and got[0].id == "doc:alpha" and got[0].text == "alpha-v2"
        assert got[1] is None
        assert got[2] is not None and got[2].id == r_uuid.id

        assert await store.delete(["doc:alpha", "doc:alpha", "missing"]) == 1
        assert await store.delete(["doc:alpha"]) == 0
        assert await store.get(["doc:alpha"]) == [None]


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
async def test_score_parity_with_in_memory(metric: str) -> None:
    mem = InMemoryVectorStore(dimensions=3, metric=metric)  # type: ignore[arg-type]
    async with QdrantVectorStore(location=":memory:", dimensions=3, metric=metric) as qd:  # type: ignore[arg-type]
        records = [
            VectorRecord(id="a", vector=[1.0, 0.0, 0.0], text="a"),
            VectorRecord(id="b", vector=[0.8, 0.6, 0.0], text="b"),
            VectorRecord(id="c", vector=[0.0, 1.0, 0.0], text="c"),
        ]
        await mem.add(records)
        await qd.add(records)

        q = [0.9, 0.1, 0.0]
        mem_hits = await mem.search(q, k=3)
        qd_hits = await qd.search(q, k=3)

        assert [h.record.id for h in qd_hits] == [h.record.id for h in mem_hits]
        for mh, qh in zip(mem_hits, qd_hits, strict=True):
            assert qh.score == pytest.approx(mh.score, abs=1e-4)


@pytest.mark.asyncio
async def test_metadata_filtering_and_unsupported_values() -> None:
    async with QdrantVectorStore(location=":memory:") as store:
        await store.add(
            [
                VectorRecord(id="1", vector=[1.0, 0.0], metadata={"lang": "en", "tier": 1, "score": 0.5}),
                VectorRecord(id="2", vector=[0.8, 0.6], metadata={"lang": "en", "tier": 2, "score": 0.9}),
            ]
        )
        hits = await store.search([1.0, 0.0], k=5, filter={"lang": "en", "tier": 2, "score": 0.9})
        assert [h.record.id for h in hits] == ["2"]

        with pytest.raises(ValueError, match="Unsupported metadata filter value type"):
            await store.search([1.0, 0.0], filter={"tags": ["a", "b"]})


@pytest.mark.asyncio
async def test_dimension_mismatch_and_collection_conflict(tmp_path: Path) -> None:
    db_path = tmp_path / "qdrant_db"
    async with QdrantVectorStore(collection_name="col1", path=db_path, metric="cosine") as s1:
        await s1.add([VectorRecord(id="p1", vector=[1.0, 0.0], text="persisted")])

    # Reopen and verify persistence
    async with QdrantVectorStore(collection_name="col1", path=db_path, metric="cosine") as s2:
        got = await s2.get(["p1"])
        assert got[0] is not None and got[0].text == "persisted"
        with pytest.raises(ValueError, match="dimension mismatch"):
            await s2.search([1.0, 0.0, 0.0])

    # Conflicting metric on existing collection
    async with QdrantVectorStore(collection_name="col1", path=db_path, metric="euclidean") as s_bad:
        with pytest.raises(VectorStoreError, match="uses distance"):
            await s_bad.search([1.0, 0.0])


@pytest.mark.asyncio
async def test_concurrent_init_and_external_client_lifecycle() -> None:
    ext_client = AsyncQdrantClient(location=":memory:")
    store = QdrantVectorStore(client=ext_client, collection_name="conc")
    await asyncio.gather(
        *(store.add([VectorRecord(id=f"r-{i}", vector=[float(i + 1), 1.0])]) for i in range(10))
    )
    assert store.dimensions == 2
    # aclose must not close caller-owned client
    await store.aclose()
    assert await ext_client.collection_exists("conc")
    await ext_client.close()
