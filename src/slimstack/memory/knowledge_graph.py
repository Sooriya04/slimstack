"""Async-first knowledge graph memory composing Model and LongTermMemory."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from slimstack.memory.long_term import LongTermMemory
from slimstack.models import Model
from slimstack.types.messages import Message

_RELATION_KIND = "relation"

_EXTRACTION_SYSTEM_PROMPT = (
    "Extract factual relationships (triples) between entities from the conversation. "
    "Return ONLY a JSON array of objects with keys: "
    '"subject" (string), "predicate" (string), and "object" (string). '
    "If no relationships are present, return []."
)


def _norm(value: str) -> str:
    return " ".join(value.strip().lower().split())


class Relation(BaseModel):
    """A directed relationship triple between two entities."""

    model_config = ConfigDict(frozen=True)

    subject: str
    predicate: str
    object: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None

    @field_validator("metadata", mode="after")
    @classmethod
    def _copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return dict(value)


class KnowledgeGraphMemory:
    """Stores, extracts, queries, and traverses entity relationships using Model and LongTermMemory."""

    def __init__(self, model: Model, memory: LongTermMemory) -> None:
        self._model = model
        self._memory = memory

    def _relation_id(self, subject: str, predicate: str, obj: str) -> str:
        s, p, o = _norm(subject), _norm(predicate), _norm(obj)
        if not s or not p or not o:
            raise ValueError("subject, predicate, and object must be non-empty strings.")
        uid = self._memory._user_id or "_"
        sid = self._memory._session_id or "_"
        return f"rel:{uid}:{sid}:{s}:{p}:{o}"

    @staticmethod
    def _parse_triples(raw: str | None) -> list[tuple[str, str, str]]:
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

        triples: list[tuple[str, str, str]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            subj = item.get("subject")
            pred = item.get("predicate")
            obj = item.get("object")
            if (
                isinstance(subj, str)
                and subj.strip()
                and isinstance(pred, str)
                and pred.strip()
                and isinstance(obj, str)
                and obj.strip()
            ):
                triples.append((subj.strip(), pred.strip(), obj.strip()))
        return triples

    async def add(
        self,
        subject: str,
        predicate: str,
        object: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Relation:
        """Store or upsert a relationship triple."""
        rid = self._relation_id(subject, predicate, object)
        s, p, o = subject.strip(), predicate.strip(), object.strip()
        meta = dict(metadata) if metadata is not None else {}
        meta.update(
            {
                "kind": _RELATION_KIND,
                "subject": _norm(s),
                "predicate": _norm(p),
                "object": _norm(o),
                "subject_display": s,
                "predicate_display": p,
                "object_display": o,
            }
        )
        await self._memory.add(f"{s} {p} {o}", id=rid, metadata=meta)
        return Relation(subject=s, predicate=p, object=o, metadata=meta)

    async def extract_and_store(
        self,
        messages: Message | Sequence[Message],
    ) -> list[Relation]:
        """Extract relationship triples from message(s) and store them."""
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
        triples = self._parse_triples(response.message.content)
        stored: list[Relation] = []
        for subj, pred, obj in triples:
            stored.append(await self.add(subj, pred, obj))
        return stored

    async def get_relations(
        self,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        object: str | None = None,
        k: int = 20,
    ) -> list[Relation]:
        """Retrieve relations matching any combination of subject, predicate, and object."""
        flt: dict[str, Any] = {"kind": _RELATION_KIND}
        query_parts: list[str] = []
        if subject is not None:
            flt["subject"] = _norm(subject)
            query_parts.append(subject.strip())
        if predicate is not None:
            flt["predicate"] = _norm(predicate)
            query_parts.append(predicate.strip())
        if object is not None:
            flt["object"] = _norm(object)
            query_parts.append(object.strip())

        query = " ".join(query_parts) or "relationship"
        entries = await self._memory.search(query, k=k, filter=flt)
        return [
            Relation(
                subject=e.metadata.get("subject_display", e.metadata.get("subject", "")),
                predicate=e.metadata.get("predicate_display", e.metadata.get("predicate", "")),
                object=e.metadata.get("object_display", e.metadata.get("object", "")),
                metadata=e.metadata,
                score=e.score,
            )
            for e in entries
        ]

    async def search(
        self,
        query: str,
        *,
        k: int = 5,
        score_threshold: float | None = None,
    ) -> list[Relation]:
        """Semantically search stored relationship triples."""
        entries = await self._memory.search(
            query,
            k=k,
            filter={"kind": _RELATION_KIND},
            score_threshold=score_threshold,
        )
        return [
            Relation(
                subject=e.metadata.get("subject_display", e.metadata.get("subject", "")),
                predicate=e.metadata.get("predicate_display", e.metadata.get("predicate", "")),
                object=e.metadata.get("object_display", e.metadata.get("object", "")),
                metadata=e.metadata,
                score=e.score,
            )
            for e in entries
        ]

    async def traverse(
        self,
        entity: str,
        *,
        depth: int = 2,
        k_per_hop: int = 10,
    ) -> list[Relation]:
        """Breadth-first traversal of outgoing relations starting from entity."""
        if not isinstance(entity, str) or not entity.strip():
            raise ValueError("entity must be a non-empty string.")
        if isinstance(depth, bool) or not isinstance(depth, int) or depth <= 0:
            raise ValueError("depth must be a positive integer.")

        visited_nodes: set[str] = {_norm(entity)}
        seen_edges: set[tuple[str, str, str]] = set()
        results: list[Relation] = []
        queue: deque[tuple[str, int]] = deque([(entity.strip(), 0)])

        while queue:
            current, d = queue.popleft()
            if d >= depth:
                continue
            rels = await self.get_relations(subject=current, k=k_per_hop)
            for rel in rels:
                edge_key = (_norm(rel.subject), _norm(rel.predicate), _norm(rel.object))
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    results.append(rel)
                next_norm = _norm(rel.object)
                if next_norm not in visited_nodes:
                    visited_nodes.add(next_norm)
                    queue.append((rel.object, d + 1))

        return results

    async def delete(self, subject: str, predicate: str, object: str) -> bool:
        """Delete a relationship triple, returning True if it existed."""
        rid = self._relation_id(subject, predicate, object)
        return (await self._memory.delete([rid])) > 0
