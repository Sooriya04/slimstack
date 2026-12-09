"""Tests for EntityMemory and Entity."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from slimstack.memory import Entity, EntityMemory, LongTermMemory
from slimstack.types.engine import ModelResponse
from slimstack.types.messages import Message
from slimstack.vectorstores.memory import InMemoryVectorStore


class _FakeEmbedder:
    @property
    def dimensions(self) -> int:
        return 3

    def _vec(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "slimstack" in lower else 0.1,
            1.0 if "python" in lower else 0.1,
            1.0 if "alice" in lower else 0.1,
        ]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class _FakeModel:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    async def agenerate(self, messages: list[Message], **_: object) -> ModelResponse:
        content = self._responses.pop(0) if self._responses else "[]"
        return ModelResponse(message=Message(role="assistant", content=content))


@pytest.mark.asyncio
async def test_extract_store_get_merge_and_delete() -> None:
    model = _FakeModel(
        [
            '[{"name": "SlimStack", "entity_type": "project", "facts": "Minimal async AI stack."}]',
            '[{"name": "SlimStack", "entity_type": "project", "facts": "Written in Python."}]',
            "Minimal async AI stack written in Python.",
        ]
    )
    ltm = LongTermMemory(_FakeEmbedder(), InMemoryVectorStore(dimensions=3), user_id="u1")
    em = EntityMemory(model, ltm)  # type: ignore[arg-type]

    stored = await em.extract_and_store(Message(role="user", content="We are building SlimStack."))
    assert len(stored) == 1
    assert isinstance(stored[0], Entity)
    assert stored[0].name == "SlimStack"
    assert stored[0].summary == "Minimal async AI stack."

    # Exact lookup (case/whitespace insensitive)
    fetched = await em.get("  slimstack ")
    assert fetched is not None
    assert fetched.summary == "Minimal async AI stack."
    assert fetched.entity_type == "project"

    # Merge new facts into existing entity
    updated = await em.extract_and_store(Message(role="user", content="SlimStack is written in Python."))
    assert len(updated) == 1
    assert updated[0].summary == "Minimal async AI stack written in Python."

    # Delete
    assert await em.delete("SlimStack") is True
    assert await em.delete("SlimStack") is False
    assert await em.get("SlimStack") is None


@pytest.mark.asyncio
async def test_entity_search_with_type_filter() -> None:
    model = _FakeModel(
        [
            '[{"name": "Alice", "entity_type": "person", "facts": "Alice builds Python tools."}, '
            '{"name": "SlimStack", "entity_type": "project", "facts": "SlimStack is an AI library."}]'
        ]
    )
    ltm = LongTermMemory(_FakeEmbedder(), InMemoryVectorStore(dimensions=3), user_id="u1")
    em = EntityMemory(model, ltm)  # type: ignore[arg-type]

    await em.extract_and_store([Message(role="user", content="Alice builds SlimStack in Python.")])

    people = await em.search("Python", entity_type="person")
    assert len(people) == 1
    assert people[0].name == "Alice"
    assert people[0].score is not None

    all_hits = await em.search("SlimStack", k=5)
    assert len(all_hits) == 2


@pytest.mark.asyncio
async def test_empty_messages_and_invalid_name() -> None:
    model = _FakeModel([])
    ltm = LongTermMemory(_FakeEmbedder(), InMemoryVectorStore(dimensions=3))
    em = EntityMemory(model, ltm)  # type: ignore[arg-type]

    assert await em.extract_and_store(Message(role="user", content="   ")) == []
    with pytest.raises(ValueError, match="Entity name"):
        await em.get("  ")
