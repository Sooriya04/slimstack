"""Tests for ChromaVectorStore adapter."""

from __future__ import annotations

import asyncio
import builtins
import sys
import time
from pathlib import Path
from typing import Any

import pytest

chromadb = pytest.importorskip("chromadb")

from slimstack import VectorRecord, VectorStore, VectorStoreError  # noqa: E402
from slimstack.vectorstores import ChromaVectorStore  # noqa: E402


def test_optional_dependency_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "chromadb":
            raise ImportError("No module named 'chromadb'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "chromadb", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match="slimstack\\[chroma\\]"):
        ChromaVectorStore(collection_name="missing_dep")


def test_init_validation_and_protocol(tmp_path: Path) -> None:
    store = ChromaVectorStore(collection_name="proto_test", path=tmp_path)
    assert isinstance(store, VectorStore)
    assert store.dimensions is None
    assert store.metric == "cosine"

    with pytest.raises(ValueError, match="collection_name"):
        ChromaVectorStore(collection_name="", path=tmp_path)
    with pytest.raises(ValueError, match="dimensions"):
        ChromaVectorStore(collection_name="bad_dim", path=tmp_path, dimensions=0)
    with pytest.raises(ValueError, match="Unsupported metric"):
        ChromaVectorStore(collection_name="bad_metric", path=tmp_path, metric="manhattan")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_add_upsert_get_and_delete(tmp_path: Path) -> None:
    store = ChromaVectorStore(collection_name="crud_test", path=tmp_path)
    assert await store.add([]) == []
    assert await store.get([]) == []
    assert await store.delete([]) == 0

    r1 = VectorRecord(id="id1", vector=[1.0, 0.0], text="alpha", metadata={"tag": "a"})
    r2 = VectorRecord(id="id2", vector=[0.0, 1.0], text="beta", metadata={"tag": "b"})
    assert await store.add([r1, r2]) == ["id1", "id2"]
    assert store.dimensions == 2

    # Upsert
    r1_new = VectorRecord(id="id1", vector=[0.8, 0.6], text="alpha-v2", metadata={"tag": "a2"})
    assert await store.add([r1_new]) == ["id1"]

    fetched = await store.get(["id2", "missing", "id1"])
    assert fetched[0] == r2
    assert fetched[1] is None
    assert fetched[2] is not None
    assert fetched[2].id == r1_new.id
    assert fetched[2].text == r1_new.text
    assert fetched[2].metadata == r1_new.metadata
    assert fetched[2].vector == pytest.approx(r1_new.vector)

    # Idempotent delete
    assert await store.delete(["id1", "id1", "missing"]) == 1
    assert await store.delete(["id1"]) == 0
    assert await store.get(["id1", "id2"]) == [None, r2]


@pytest.mark.asyncio
async def test_dimension_validation(tmp_path: Path) -> None:
    store = ChromaVectorStore(collection_name="dim_test", path=tmp_path, dimensions=2)
    with pytest.raises(ValueError, match="dimension mismatch"):
        await store.add([VectorRecord(id="bad", vector=[1.0, 2.0, 3.0])])
    with pytest.raises(ValueError, match="dimension mismatch"):
        await store.search([1.0, 2.0, 3.0])


@pytest.mark.asyncio
async def test_search_cosine_and_metadata_filtering(tmp_path: Path) -> None:
    store = ChromaVectorStore(collection_name="search_test", path=tmp_path, metric="cosine")
    assert await store.search([1.0, 0.0]) == []

    r1 = VectorRecord(id="1", vector=[1.0, 0.0], text="exact", metadata={"lang": "en", "tier": 1})
    r2 = VectorRecord(id="2", vector=[0.8, 0.6], text="close", metadata={"lang": "en", "tier": 2})
    r3 = VectorRecord(id="3", vector=[0.0, 1.0], text="ortho", metadata={"lang": "fr", "tier": 1})
    await store.add([r1, r2, r3])

    hits = await store.search([1.0, 0.0], k=2)
    assert [h.record.id for h in hits] == ["1", "2"]
    assert hits[0].score >= hits[1].score

    filtered = await store.search([1.0, 0.0], k=5, filter={"lang": "en", "tier": 2})
    assert [h.record.id for h in filtered] == ["2"]

    with pytest.raises(ValueError, match="k must be a positive integer"):
        await store.search([1.0, 0.0], k=0)


@pytest.mark.asyncio
async def test_persistence_and_reopening(tmp_path: Path) -> None:
    db_dir = tmp_path / "chroma_db"
    store1 = ChromaVectorStore(collection_name="persist_col", path=db_dir)
    rec = VectorRecord(id="p1", vector=[1.0, 0.0, 0.0], text="persisted", metadata={"k": "v"})
    await store1.add([rec])

    # Reopen from the same directory
    store2 = ChromaVectorStore(collection_name="persist_col", path=db_dir)
    got = await store2.get(["p1"])
    assert got == [rec]

    hits = await store2.search([1.0, 0.0, 0.0], k=1)
    assert len(hits) == 1
    assert hits[0].record == rec


@pytest.mark.asyncio
async def test_error_translation(tmp_path: Path) -> None:
    class BrokenClient:
        def get_or_create_collection(self, **kwargs: Any) -> Any:
            raise RuntimeError("boom")

    with pytest.raises(VectorStoreError, match="Failed to initialize Chroma collection"):
        ChromaVectorStore(collection_name="broken", client=BrokenClient())


@pytest.mark.asyncio
async def test_dot_euclidean_and_zero_norm_cosine(tmp_path: Path) -> None:
    cos_store = ChromaVectorStore(collection_name="cos_zero", path=tmp_path, metric="cosine")
    with pytest.raises(ValueError, match="zero-norm"):
        await cos_store.add([VectorRecord(id="z", vector=[0.0, 0.0])])
    await cos_store.add([VectorRecord(id="u", vector=[1.0, 0.0])])
    with pytest.raises(ValueError, match="zero-norm"):
        await cos_store.search([0.0, 0.0])

    dot_store = ChromaVectorStore(collection_name="dot_test", path=tmp_path, metric="dot")
    await dot_store.add(
        [VectorRecord(id="a", vector=[2.0, 0.0]), VectorRecord(id="b", vector=[0.5, 0.0])]
    )
    dot_hits = await dot_store.search([1.0, 0.0], k=2)
    assert [h.record.id for h in dot_hits] == ["a", "b"]
    assert dot_hits[0].score > dot_hits[1].score

    l2_store = ChromaVectorStore(collection_name="l2_test", path=tmp_path, metric="euclidean")
    await l2_store.add(
        [VectorRecord(id="near", vector=[1.0, 0.0]), VectorRecord(id="far", vector=[5.0, 0.0])]
    )
    l2_hits = await l2_store.search([0.0, 0.0], k=2)
    assert [h.record.id for h in l2_hits] == ["near", "far"]
    assert l2_hits[0].score == pytest.approx(-1.0)
    assert l2_hits[1].score == pytest.approx(-5.0)


@pytest.mark.asyncio
async def test_concurrent_add_locks_dimensions_atomically(tmp_path: Path) -> None:
    store = ChromaVectorStore(collection_name="concurrent_dim_test", path=tmp_path)
    assert store.dimensions is None

    original_upsert = store._collection.upsert
    upsert_calls: list[list[str]] = []

    def slow_upsert(*args: Any, **kwargs: Any) -> Any:
        upsert_calls.append(list(kwargs["ids"]))
        time.sleep(0.05)
        return original_upsert(*args, **kwargs)

    store._collection.upsert = slow_upsert

    results = await asyncio.gather(
        store.add([VectorRecord(id="dim2", vector=[1.0, 0.0])]),
        store.add([VectorRecord(id="dim3", vector=[1.0, 0.0, 0.0])]),
        return_exceptions=True,
    )

    successes = [r for r in results if isinstance(r, list)]
    failures = [r for r in results if isinstance(r, BaseException)]

    assert successes == [["dim2"]]
    assert len(failures) == 1
    assert isinstance(failures[0], ValueError)
    assert "dimension mismatch" in str(failures[0])
    assert upsert_calls == [["dim2"]]
    assert store.dimensions == 2
    assert await store.get(["dim2", "dim3"]) == [
        VectorRecord(id="dim2", vector=[1.0, 0.0]),
        None,
    ]
