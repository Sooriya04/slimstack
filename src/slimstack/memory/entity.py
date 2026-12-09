"""Async-first entity memory composing Model and LongTermMemory."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from slimstack.memory.long_term import LongTermMemory
from slimstack.models import Model
from slimstack.types.messages import Message

_ENTITY_KIND = "entity"

_EXTRACTION_SYSTEM_PROMPT = (
    "Extract named entities (people, organizations, projects, technologies, locations) "
    "and concise factual statements about each from the conversation. "
    "Return ONLY a JSON array of objects with keys: "
    '"name" (string), "entity_type" (string), and "facts" (string). '
    "If no entities are present, return []."
)

_MERGE_SYSTEM_PROMPT = (
    "Merge the existing summary of an entity with newly observed facts into a single "
    "concise, accurate summary without losing important prior details. "
    "Return ONLY the merged summary text."
)


class Entity(BaseModel):
    """A structured entity retained across conversations."""

    model_config = ConfigDict(frozen=True)

    name: str
    entity_type: str = "unknown"
    summary: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None

    @field_validator("metadata", mode="after")
    @classmethod
    def _copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return dict(value)


class EntityMemory:
    """Extracts, consolidates, and retrieves structured entities using Model and LongTermMemory."""

    def __init__(self, model: Model, memory: LongTermMemory) -> None:
        self._model = model
        self._memory = memory

    def _entity_id(self, name: str) -> str:
        normalized = " ".join(name.strip().lower().split())
        if not normalized:
            raise ValueError("Entity name must not be empty.")
        uid = self._memory._user_id or "_"
        sid = self._memory._session_id or "_"
        return f"entity:{uid}:{sid}:{normalized}"

    @staticmethod
    def _parse_extracted(raw: str | None) -> list[dict[str, str]]:
        if not raw or not raw.strip():
            return []
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3:
                text = "\n".join(lines[1:-1]).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
        if not isinstance(data, list):
            return []

        results: list[dict[str, str]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            facts = item.get("facts")
            entity_type = item.get("entity_type") or "unknown"
            if (
                isinstance(name, str)
                and name.strip()
                and isinstance(facts, str)
                and facts.strip()
                and isinstance(entity_type, str)
            ):
                results.append(
                    {
                        "name": name.strip(),
                        "entity_type": entity_type.strip() or "unknown",
                        "facts": facts.strip(),
                    }
                )
        return results

    async def extract_and_store(
        self,
        messages: Message | Sequence[Message],
    ) -> list[Entity]:
        """Extract entities from message(s) and store or merge them into LongTermMemory."""
        msg_list = [messages] if isinstance(messages, Message) else list(messages)
        text_parts = [
            f"{m.role}: {m.content.strip()}"
            for m in msg_list
            if isinstance(m, Message) and m.content and m.content.strip()
        ]
        if not text_parts:
            return []

        response = await self._model.agenerate(
            [
                Message(role="system", content=_EXTRACTION_SYSTEM_PROMPT),
                Message(role="user", content="\n".join(text_parts)),
            ]
        )
        extracted = self._parse_extracted(response.message.content)
        stored: list[Entity] = []

        for item in extracted:
            name = item["name"]
            entity_type = item["entity_type"]
            facts = item["facts"]
            eid = self._entity_id(name)

            existing = (await self._memory.get([eid]))[0]
            if existing is None:
                summary = facts
                meta = {
                    "kind": _ENTITY_KIND,
                    "entity_name": name,
                    "entity_type": entity_type,
                }
                await self._memory.add(summary, id=eid, metadata=meta)
            else:
                merge_resp = await self._model.agenerate(
                    [
                        Message(role="system", content=_MERGE_SYSTEM_PROMPT),
                        Message(
                            role="user",
                            content=f"Existing summary:\n{existing.content}\n\nNew facts:\n{facts}",
                        ),
                    ]
                )
                summary = (merge_resp.message.content or "").strip() or f"{existing.content}\n{facts}"
                meta = {
                    **existing.metadata,
                    "kind": _ENTITY_KIND,
                    "entity_name": name,
                    "entity_type": entity_type,
                }
                await self._memory.update(eid, summary, metadata=meta)

            stored.append(
                Entity(
                    name=name,
                    entity_type=entity_type,
                    summary=summary,
                    metadata=meta,
                )
            )
        return stored

    async def get(self, name: str) -> Entity | None:
        """Retrieve a stored entity by exact name."""
        eid = self._entity_id(name)
        entry = (await self._memory.get([eid]))[0]
        if entry is None:
            return None
        return Entity(
            name=entry.metadata.get("entity_name", name),
            entity_type=entry.metadata.get("entity_type", "unknown"),
            summary=entry.content,
            metadata=entry.metadata,
            score=None,
        )

    async def search(
        self,
        query: str,
        *,
        k: int = 5,
        entity_type: str | None = None,
        score_threshold: float | None = None,
    ) -> list[Entity]:
        """Semantically search stored entities, optionally filtered by entity_type."""
        flt: dict[str, Any] = {"kind": _ENTITY_KIND}
        if entity_type is not None:
            flt["entity_type"] = entity_type
        entries = await self._memory.search(
            query,
            k=k,
            filter=flt,
            score_threshold=score_threshold,
        )
        return [
            Entity(
                name=e.metadata.get("entity_name", e.id),
                entity_type=e.metadata.get("entity_type", "unknown"),
                summary=e.content,
                metadata=e.metadata,
                score=e.score,
            )
            for e in entries
        ]

    async def delete(self, name: str) -> bool:
        """Delete an entity by name, returning True if it existed."""
        eid = self._entity_id(name)
        return (await self._memory.delete([eid])) > 0
