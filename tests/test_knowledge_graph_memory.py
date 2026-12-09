"""Tests for KnowledgeGraphMemory and Relation."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from slimstack.memory import KnowledgeGraphMemory, LongTermMemory, Relation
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
            1.0 if "python" in lower else 0.1,
            1.0 if "slimstack" in lower else 0.1,
            1.0 if "backend" in lower else 0.1,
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
async def test_add_get_relations_search_and_delete() -> None:
    ltm = LongTermMemory(_FakeEmbedder(), InMemoryVectorStore(dimensions=3), user_id="u1")
    kg = KnowledgeGraphMemory(_FakeModel([]), ltm)  # type: ignore[arg-type]

    rel = await kg.add("SlimStack", "built_with", "Python")
    assert isinstance(rel, Relation)
    assert rel.subject == "SlimStack"
    assert rel.predicate == "built_with"
    assert rel.object == "Python"

    by_subj = await kg.get_relations(subject="slimstack")
    assert len(by_subj) == 1
    assert by_subj[0].object == "Python"

    hits = await kg.search("Python")
    assert len(hits) == 1
    assert hits[0].score is not None

    assert await kg.delete("SlimStack", "built_with", "Python") is True
    assert await kg.delete("SlimStack", "built_with", "Python") is False
    assert await kg.get_relations(subject="SlimStack") == []


@pytest.mark.asyncio
async def test_extract_and_traverse_with_cycles() -> None:
    model = _FakeModel(
        [
            '[{"subject": "User", "predicate": "works_on", "object": "SlimStack"}, '
            '{"subject": "SlimStack", "predicate": "built_with", "object": "Python"}, '
            '{"subject": "Python", "predicate": "used_for", "object": "Backend Development"}, '
            '{"subject": "Python", "predicate": "powers", "object": "User"}]'
        ]
    )
    ltm = LongTermMemory(_FakeEmbedder(), InMemoryVectorStore(dimensions=3), user_id="u1")
    kg = KnowledgeGraphMemory(model, ltm)  # type: ignore[arg-type]

    stored = await kg.extract_and_store(
        Message(role="user", content="I work on SlimStack, built with Python for Backend Development.")
    )
    assert len(stored) == 4

    # 2-hop traversal from User: User -> SlimStack -> Python
    hop2 = await kg.traverse("User", depth=2)
    triples = {(r.subject, r.predicate, r.object) for r in hop2}
    assert ("User", "works_on", "SlimStack") in triples
    assert ("SlimStack", "built_with", "Python") in triples
    assert ("Python", "used_for", "Backend Development") not in triples


@pytest.mark.asyncio
async def test_validation_errors() -> None:
    ltm = LongTermMemory(_FakeEmbedder(), InMemoryVectorStore(dimensions=3))
    kg = KnowledgeGraphMemory(_FakeModel([]), ltm)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-empty"):
        await kg.add("  ", "pred", "obj")
    with pytest.raises(ValueError, match="entity"):
        await kg.traverse("  ")
    with pytest.raises(ValueError, match="depth"):
        await kg.traverse("User", depth=0)
