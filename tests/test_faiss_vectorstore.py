"""Tests for FAISSVectorStore adapter."""

from __future__ import annotations

import asyncio
import builtins
import json
import sys
from pathlib import Path
from typing import Any

import pytest

faiss = pytest.importorskip("faiss")

from slimstack import InMemoryVectorStore, VectorRecord, VectorStore, VectorStoreError  # noqa: E402
from slimstack.vectorstores import FAISSVectorStore  # noqa: E402


def test_optional_dependency_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"faiss", "numpy"}:
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "faiss", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match="uv add --optional faiss faiss-cpu"):
        FAISSVectorStore(dimensions=3)


def test_init_and_protocol() -> None:
    store = FAISSVectorStore(dimensions=4, metric="cosine")
    assert isinstance(store, VectorStore)
    assert store.dimensions == 4
    assert store.metric == "cosine"

    with pytest.raises(ValueError, match="positive integer"):
        FAISSVectorStore(dimensions=0)
    with pytest.raises(ValueError, match="positive integer"):
        FAISSVectorStore(dimensions=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported metric"):
        FAISSVectorStore(dimensions=2, metric="manhattan")  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
async def test_score_parity_with_in_memory(metric: str) -> None:
    mem = InMemoryVectorStore(dimensions=3, metric=metric)  # type: ignore[arg-type]
    fst = FAISSVectorStore(dimensions=3, metric=metric)  # type: ignore[arg-type]

    records = [
        VectorRecord(id="a", vector=[1.0, 0.0, 0.0], text="a"),
        VectorRecord(id="b", vector=[0.8, 0.6, 0.0], text="b"),
        VectorRecord(id="c", vector=[0.0, 1.0, 0.0], text="c"),
    ]
    await mem.add(records)
    await fst.add(records)

    q = [0.9, 0.1, 0.0]
    mem_hits = await mem.search(q, k=3)
    fst_hits = await fst.search(q, k=3)

    assert [h.record.id for h in fst_hits] == [h.record.id for h in mem_hits]
    for mh, fh in zip(mem_hits, fst_hits, strict=True):
        assert fh.score == pytest.approx(mh.score, abs=1e-5)


@pytest.mark.asyncio
async def test_add_upsert_duplicate_get_and_delete() -> None:
    store = FAISSVectorStore(dimensions=2)
    assert await store.add([]) == []
    assert await store.get([]) == []
    assert await store.delete([]) == 0

    r1 = VectorRecord(id="custom:1", vector=[1.0, 0.0], text="v1", metadata={"k": "v"})
    r2 = VectorRecord(vector=[0.0, 1.0], text="uuidv7")
    r1_dup = VectorRecord(id="custom:1", vector=[0.5, 0.5], text="v2", metadata={"k": "v2"})

    ids = await store.add([r1, r2, r1_dup])
    assert ids == ["custom:1", r2.id, "custom:1"]

    got = await store.get([r2.id, "missing", "custom:1"])
    assert got == [r2, None, r1_dup]

    assert await store.delete(["custom:1", "custom:1", "missing"]) == 1
    assert await store.delete(["custom:1"]) == 0
    assert await store.get(["custom:1", r2.id]) == [None, r2]


@pytest.mark.asyncio
async def test_validation_atomic_batch_and_filters() -> None:
    store = FAISSVectorStore(dimensions=2, metric="cosine")

    # Zero-norm cosine rejected
    with pytest.raises(ValueError, match="zero-norm"):
        await store.add([VectorRecord(id="z", vector=[0.0, 0.0])])

    # Atomic batch failure on dimension mismatch
    with pytest.raises(ValueError, match="dimension mismatch"):
        await store.add([VectorRecord(id="ok", vector=[1.0, 0.0]), VectorRecord(id="bad", vector=[1.0])])
    assert await store.get(["ok"]) == [None]

    await store.add(
        [
            VectorRecord(id="1", vector=[1.0, 0.0], metadata={"lang": "en", "tier": 1}),
            VectorRecord(id="2", vector=[0.8, 0.6], metadata={"lang": "en", "tier": 2}),
        ]
    )

    with pytest.raises(ValueError, match="k must be a positive integer"):
        await store.search([1.0, 0.0], k=0)
    with pytest.raises(ValueError, match="dimension mismatch"):
        await store.search([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="zero-norm"):
        await store.search([0.0, 0.0])

    filtered = await store.search([1.0, 0.0], k=5, filter={"lang": "en", "tier": 2})
    assert [h.record.id for h in filtered] == ["2"]


@pytest.mark.asyncio
async def test_save_load_and_corruption_detection(tmp_path: Path) -> None:
    save_dir = tmp_path / "faiss_store"
    store = FAISSVectorStore(dimensions=2, metric="euclidean")
    r1 = VectorRecord(id="p1", vector=[1.0, 0.0], text="one", metadata={"a": 1})
    await store.add([r1])
    store.save(save_dir)

    loaded = FAISSVectorStore.load(save_dir)
    assert loaded.dimensions == 2
    assert loaded.metric == "euclidean"
    assert await loaded.get(["p1"]) == [r1]
    hits = await loaded.search([1.0, 0.0], k=1)
    assert hits[0].record == r1

    # Corrupt state.json
    state_path = save_dir / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["dimensions"] = 99
    state_path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(VectorStoreError, match="do not match"):
        FAISSVectorStore.load(save_dir)

    # Missing directory
    with pytest.raises(VectorStoreError, match="Missing FAISS persistence files"):
        FAISSVectorStore.load(tmp_path / "nonexistent")


@pytest.mark.asyncio
async def test_concurrency_and_cancellation_safety() -> None:
    store = FAISSVectorStore(dimensions=2, metric="cosine")
    tasks = [
        store.add([VectorRecord(id=f"r-{i}", vector=[float(i + 1), 1.0])])
        for i in range(15)
    ]
    await asyncio.gather(*tasks)

    # Start a search and cancel a concurrent task; store state must remain intact.
    t_cancel = asyncio.create_task(store.add([VectorRecord(id="c1", vector=[1.0, 2.0])]))
    t_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_cancel

    hits = await store.search([1.0, 1.0], k=5)
    assert len(hits) == 5
