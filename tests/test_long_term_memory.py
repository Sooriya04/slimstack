"""Tests for LongTermMemory and MemoryEntry."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from slimstack.memory import LongTermMemory, MemoryEntry
from slimstack.vectorstores.memory import InMemoryVectorStore


class _KeywordEmbedder:
    """Deterministic 3D embedder for testing semantic similarity."""

    @property
    def dimensions(self) -> int:
        return 3

    def _vec(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "python" in lower else 0.1,
            1.0 if "coffee" in lower else 0.1,
            1.0 if "music" in lower else 0.1,
        ]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


@pytest.mark.asyncio
async def test_add_get_update_delete_lifecycle() -> None:
    store = InMemoryVectorStore(dimensions=3)
    mem = LongTermMemory(_KeywordEmbedder(), store)

    mem_id = await mem.add("User loves Python", metadata={"topic": "tech"})
    assert isinstance(mem_id, str) and mem_id

    fetched = await mem.get([mem_id, "missing-id"])
    assert len(fetched) == 2
    assert isinstance(fetched[0], MemoryEntry)
    assert fetched[0].id == mem_id
    assert fetched[0].content == "User loves Python"
    assert fetched[0].metadata == {"topic": "tech"}
    assert fetched[0].score is None
    assert fetched[1] is None

    updated_id = await mem.update(mem_id, "User loves Python and coffee", metadata={"topic": "prefs"})
    assert updated_id == mem_id
    fetched_after = await mem.get([mem_id])
    assert fetched_after[0] is not None
    assert fetched_after[0].content == "User loves Python and coffee"
    assert fetched_after[0].metadata == {"topic": "prefs"}

    deleted = await mem.delete([mem_id, "missing-id"])
    assert deleted == 1
    assert await mem.get([mem_id]) == [None]
    assert await mem.delete([]) == 0
    assert await mem.get([]) == []


@pytest.mark.asyncio
async def test_search_and_user_session_scoping() -> None:
    store = InMemoryVectorStore(dimensions=3)
    alice_mem = LongTermMemory(_KeywordEmbedder(), store, user_id="alice", session_id="s1")
    bob_mem = LongTermMemory(_KeywordEmbedder(), store, user_id="bob", session_id="s1")

    await alice_mem.add("Alice writes Python daily")
    await alice_mem.add("Alice drinks coffee", session_id="s2")
    await bob_mem.add("Bob writes Python too")

    # Scoped to alice + s1
    hits = await alice_mem.search("Python")
    assert len(hits) == 1
    assert hits[0].content == "Alice writes Python daily"
    assert hits[0].score is not None

    # Override session_id per call
    s2_hits = await alice_mem.search("coffee", session_id="s2")
    assert len(s2_hits) == 1
    assert s2_hits[0].content == "Alice drinks coffee"

    # Scoped to bob + s1
    bob_hits = await bob_mem.search("Python")
    assert len(bob_hits) == 1
    assert bob_hits[0].content == "Bob writes Python too"


@pytest.mark.asyncio
async def test_validation_errors() -> None:
    store = InMemoryVectorStore(dimensions=3)
    mem = LongTermMemory(_KeywordEmbedder(), store)

    with pytest.raises(ValueError, match="content"):
        await mem.add("   ")
    with pytest.raises(ValueError, match="id"):
        await mem.add("valid", id="  ")
    with pytest.raises(ValueError, match="id"):
        await mem.update("  ", "valid")


@pytest.mark.asyncio
async def test_search_filter_and_score_threshold() -> None:
    store = InMemoryVectorStore(dimensions=3)
    mem = LongTermMemory(_KeywordEmbedder(), store, user_id="alice")

    await mem.add("Alice loves Python", metadata={"kind": "lang"})
    await mem.add("Alice drinks coffee", metadata={"kind": "drink"})

    filtered = await mem.search("Python", filter={"kind": "drink"})
    assert len(filtered) == 1
    assert filtered[0].content == "Alice drinks coffee"
    assert filtered[0].metadata["user_id"] == "alice"

    high_threshold = await mem.search("Python", score_threshold=0.99)
    assert len(high_threshold) == 1
    assert high_threshold[0].content == "Alice loves Python"
