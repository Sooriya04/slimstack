"""Unit tests for SlimStack vector store contracts and InMemoryVectorStore."""

from __future__ import annotations

import asyncio
import math
import time
import uuid

import pytest
from pydantic import ValidationError

from slimstack import (
    InMemoryVectorStore,
    SearchResult,
    VectorRecord,
    VectorStore,
    VectorStoreError,
)
from slimstack.vectorstores.base import compute_similarity


# ---------------------------------------------------------------------------
# 1. Core Contracts
# ---------------------------------------------------------------------------


def test_vector_record_default_uuidv7_and_ordering() -> None:
    r1 = VectorRecord(vector=[1.0, 0.0])
    time.sleep(0.002)
    r2 = VectorRecord(vector=[0.0, 1.0])

    u1 = uuid.UUID(r1.id)
    u2 = uuid.UUID(r2.id)
    assert u1.version == 7
    assert u2.version == 7
    assert isinstance(r1.id, str)
    assert r1.id < r2.id


def test_vector_record_explicit_id_and_frozen() -> None:
    rec = VectorRecord(id="custom-1", vector=[1, 2, 3], text="hello", metadata={"a": 1})
    assert rec.id == "custom-1"
    assert rec.vector == [1.0, 2.0, 3.0]
    assert rec.text == "hello"

    with pytest.raises(ValidationError):
        rec.id = "other"  # type: ignore[misc]


def test_vector_record_metadata_shallow_copy() -> None:
    meta = {"source": "doc1"}
    rec = VectorRecord(vector=[1.0], metadata=meta)
    meta["source"] = "mutated"
    assert rec.metadata["source"] == "doc1"


@pytest.mark.parametrize(
    "bad_vector",
    [
        [],
        [float("nan")],
        [float("inf")],
        [float("-inf")],
        [True, 1.0],
        ["1.0"],
    ],
)
def test_vector_record_rejects_invalid_vectors(bad_vector: list[object]) -> None:
    with pytest.raises(ValidationError):
        VectorRecord(vector=bad_vector)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
def test_search_result_rejects_non_finite_scores(bad_score: float) -> None:
    rec = VectorRecord(vector=[1.0])
    with pytest.raises(ValidationError):
        SearchResult(record=rec, score=bad_score)


def test_vector_store_protocol_runtime_checkable() -> None:
    store = InMemoryVectorStore()
    assert isinstance(store, VectorStore)
    assert issubclass(VectorStoreError, Exception)


# ---------------------------------------------------------------------------
# 2. InMemoryVectorStore Initialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_dim", [0, -1, True, 1.5])
def test_init_invalid_dimensions(bad_dim: object) -> None:
    with pytest.raises(ValueError):
        InMemoryVectorStore(dimensions=bad_dim)  # type: ignore[arg-type]


def test_init_invalid_metric() -> None:
    with pytest.raises(ValueError, match="Unsupported metric"):
        InMemoryVectorStore(metric="manhattan")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_dimension_locking_on_first_add() -> None:
    store = InMemoryVectorStore()
    assert store.dimensions is None
    await store.add([VectorRecord(vector=[1.0, 2.0, 3.0])])
    assert store.dimensions == 3


# ---------------------------------------------------------------------------
# 3. Add, Get, Delete
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_empty_single_batch_and_upsert() -> None:
    store = InMemoryVectorStore()
    assert await store.add([]) == []

    r1 = VectorRecord(id="a", vector=[1.0, 0.0], text="first")
    r2 = VectorRecord(id="b", vector=[0.0, 1.0], text="second")
    ids = await store.add([r1, r2])
    assert ids == ["a", "b"]

    # Upsert existing ID
    r1_updated = VectorRecord(id="a", vector=[0.5, 0.5], text="updated")
    assert await store.add([r1_updated]) == ["a"]
    fetched = await store.get(["a", "b"])
    assert fetched[0] == r1_updated
    assert fetched[1] == r2


@pytest.mark.asyncio
async def test_add_duplicate_ids_in_same_batch() -> None:
    store = InMemoryVectorStore()
    r1 = VectorRecord(id="dup", vector=[1.0, 0.0], text="v1")
    r2 = VectorRecord(id="dup", vector=[0.0, 1.0], text="v2")
    ids = await store.add([r1, r2])
    assert ids == ["dup", "dup"]
    assert await store.get(["dup"]) == [r2]


@pytest.mark.asyncio
async def test_add_dimension_mismatch_is_atomic() -> None:
    store = InMemoryVectorStore(dimensions=2)
    r_ok = VectorRecord(id="ok", vector=[1.0, 2.0])
    r_bad = VectorRecord(id="bad", vector=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="dimension mismatch"):
        await store.add([r_ok, r_bad])

    assert await store.get(["ok", "bad"]) == [None, None]


@pytest.mark.asyncio
async def test_get_ordering_and_missing() -> None:
    store = InMemoryVectorStore()
    assert await store.get([]) == []

    r1 = VectorRecord(id="1", vector=[1.0])
    r2 = VectorRecord(id="2", vector=[2.0])
    await store.add([r1, r2])

    assert await store.get(["2", "missing", "1"]) == [r2, None, r1]


@pytest.mark.asyncio
async def test_delete_idempotent_and_counts() -> None:
    store = InMemoryVectorStore()
    await store.add([VectorRecord(id="1", vector=[1.0]), VectorRecord(id="2", vector=[2.0])])

    assert await store.delete(["1", "1", "missing"]) == 1
    assert await store.delete(["1"]) == 0
    assert await store.get(["1", "2"]) == [None, VectorRecord(id="2", vector=[2.0])]


@pytest.mark.asyncio
async def test_delete_by_metadata_filter_and_validation() -> None:
    store = InMemoryVectorStore()
    await store.add(
        [
            VectorRecord(id="1", vector=[1.0], metadata={"source": "a.md", "page": 1}),
            VectorRecord(id="2", vector=[2.0], metadata={"source": "a.md", "page": 2}),
            VectorRecord(id="3", vector=[3.0], metadata={"source": "b.md", "page": 1}),
        ]
    )

    with pytest.raises(ValueError, match="Must specify"):
        await store.delete()
    with pytest.raises(ValueError, match="must not be empty"):
        await store.delete(filter={})
    with pytest.raises(TypeError, match="sequence of record ID"):
        await store.delete("1")  # type: ignore[arg-type]

    # Intersection of ids + filter deletes only matching subset
    assert await store.delete(["1", "3"], filter={"source": "a.md"}) == 1
    assert await store.get(["1", "2", "3"]) == [
        None,
        VectorRecord(id="2", vector=[2.0], metadata={"source": "a.md", "page": 2}),
        VectorRecord(id="3", vector=[3.0], metadata={"source": "b.md", "page": 1}),
    ]

    # Filter-only deletion deletes remaining records matching source=a.md
    assert await store.delete(filter={"source": "a.md"}) == 1
    assert await store.delete(filter={"source": "a.md"}) == 0
    assert await store.get(["2", "3"]) == [
        None,
        VectorRecord(id="3", vector=[3.0], metadata={"source": "b.md", "page": 1}),
    ]


# ---------------------------------------------------------------------------
# 4. Similarity Mathematics
# ---------------------------------------------------------------------------


def test_compute_similarity_cosine() -> None:
    assert compute_similarity([1.0, 0.0], [1.0, 0.0], "cosine") == pytest.approx(1.0)
    assert compute_similarity([1.0, 0.0], [-1.0, 0.0], "cosine") == pytest.approx(-1.0)
    assert compute_similarity([1.0, 0.0], [0.0, 1.0], "cosine") == pytest.approx(0.0)
    assert compute_similarity([2.0, 0.0], [10.0, 0.0], "cosine") == pytest.approx(1.0)
    # Floating-point overshoot clamping
    v = [1.0 / math.sqrt(3.0)] * 3
    score = compute_similarity(v, v, "cosine")
    assert -1.0 <= score <= 1.0


def test_compute_similarity_dot_and_euclidean() -> None:
    assert compute_similarity([2.0, -3.0], [4.0, 5.0], "dot") == pytest.approx(-7.0)
    assert compute_similarity([1.0, 2.0], [1.0, 2.0], "euclidean") == pytest.approx(0.0)
    assert compute_similarity([0.0, 0.0], [3.0, 4.0], "euclidean") == pytest.approx(-5.0)
    # Higher score = more similar
    close = compute_similarity([0.0, 0.0], [1.0, 0.0], "euclidean")
    far = compute_similarity([0.0, 0.0], [5.0, 0.0], "euclidean")
    assert close > far


def test_compute_similarity_errors() -> None:
    with pytest.raises(ValueError, match="zero-norm"):
        compute_similarity([0.0, 0.0], [1.0, 0.0], "cosine")
    with pytest.raises(ValueError, match="zero-norm"):
        compute_similarity([1.0, 0.0], [0.0, 0.0], "cosine")
    with pytest.raises(ValueError, match="dimensions must match"):
        compute_similarity([1.0], [1.0, 2.0], "dot")
    with pytest.raises(ValueError, match="empty"):
        compute_similarity([], [], "dot")


# ---------------------------------------------------------------------------
# 5. Search
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_ranking_k_and_filters() -> None:
    store = InMemoryVectorStore(metric="cosine")
    assert await store.search([1.0, 0.0]) == []

    r1 = VectorRecord(id="1", vector=[1.0, 0.0], metadata={"lang": "en", "tag": "a"})
    r2 = VectorRecord(id="2", vector=[0.8, 0.6], metadata={"lang": "en", "tag": "b"})
    r3 = VectorRecord(id="3", vector=[0.0, 1.0], metadata={"lang": "fr", "tag": "a"})
    await store.add([r1, r2, r3])

    hits = await store.search([1.0, 0.0], k=2)
    assert [h.record.id for h in hits] == ["1", "2"]
    assert hits[0].score > hits[1].score

    # Multiple metadata conditions
    filtered = await store.search([1.0, 0.0], k=5, filter={"lang": "en", "tag": "b"})
    assert [h.record.id for h in filtered] == ["2"]

    # No matching records
    assert await store.search([1.0, 0.0], filter={"lang": "de"}) == []


@pytest.mark.asyncio
async def test_search_validation_and_ties() -> None:
    store = InMemoryVectorStore(dimensions=2, metric="dot")
    await store.add(
        [
            VectorRecord(id="first", vector=[1.0, 0.0]),
            VectorRecord(id="second", vector=[1.0, 0.0]),
        ]
    )

    ties = await store.search([1.0, 0.0], k=2)
    assert [h.record.id for h in ties] == ["first", "second"]

    with pytest.raises(ValueError, match="k must be a positive integer"):
        await store.search([1.0, 0.0], k=0)
    with pytest.raises(ValueError, match="k must be a positive integer"):
        await store.search([1.0, 0.0], k=-1)
    with pytest.raises(ValueError, match="dimension mismatch"):
        await store.search([1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# 6. Concurrency & Atomicity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_adds_and_upserts() -> None:
    store = InMemoryVectorStore()
    batches = [
        [VectorRecord(id=f"r-{i}", vector=[float(i), 1.0])]
        for i in range(20)
    ]
    await asyncio.gather(*(store.add(b) for b in batches))
    assert store.dimensions == 2
    fetched = await store.get([f"r-{i}" for i in range(20)])
    assert all(r is not None for r in fetched)
