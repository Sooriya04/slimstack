"""Async-first long-term semantic memory backed by Retrieval and VectorStore."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator
from uuid6 import uuid7

from slimstack.embeddings.base import Embedder
from slimstack.retrieval import Retrieval
from slimstack.types.documents import Document
from slimstack.vectorstores.base import VectorStore

_USER_ID_KEY = "user_id"
_SESSION_ID_KEY = "session_id"


class MemoryEntry(BaseModel):
    """A stored long-term memory entry with optional similarity score."""

    model_config = ConfigDict(frozen=True)

    id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None

    @field_validator("metadata", mode="after")
    @classmethod
    def _copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return dict(value)


class LongTermMemory:
    """Persistent, user/session-scoped semantic memory composing Retrieval and VectorStore."""

    def __init__(
        self,
        embedder: Embedder,
        vectorstore: VectorStore,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        self._retrieval = Retrieval(embedder, vectorstore)
        self._vectorstore = vectorstore
        self._user_id = user_id
        self._session_id = session_id

    def _build_metadata(
        self,
        metadata: Mapping[str, Any] | None,
        user_id: str | None,
        session_id: str | None,
    ) -> dict[str, Any]:
        merged = dict(metadata) if metadata is not None else {}
        uid = user_id if user_id is not None else self._user_id
        sid = session_id if session_id is not None else self._session_id
        if uid is not None:
            merged[_USER_ID_KEY] = uid
        if sid is not None:
            merged[_SESSION_ID_KEY] = sid
        return merged

    def _build_filter(
        self,
        filter: Mapping[str, Any] | None,
        user_id: str | None,
        session_id: str | None,
    ) -> dict[str, Any] | None:
        merged = dict(filter) if filter is not None else {}
        uid = user_id if user_id is not None else self._user_id
        sid = session_id if session_id is not None else self._session_id
        if uid is not None:
            merged[_USER_ID_KEY] = uid
        if sid is not None:
            merged[_SESSION_ID_KEY] = sid
        return merged or None

    async def add(
        self,
        content: str,
        *,
        id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Embed and store a memory entry, returning its ID."""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string.")
        entry_id = id if id is not None else str(uuid7())
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise ValueError("id must be a non-empty string.")

        doc = Document(
            id=entry_id,
            content=content,
            metadata=self._build_metadata(metadata, user_id, session_id),
        )
        ids = await self._retrieval.ingest([doc])
        return ids[0]

    async def search(
        self,
        query: str,
        *,
        k: int = 5,
        filter: Mapping[str, Any] | None = None,
        score_threshold: float | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> list[MemoryEntry]:
        """Semantically search stored memories, scoped by user_id/session_id if set."""
        effective_filter = self._build_filter(filter, user_id, session_id)
        chunks = await self._retrieval.search(
            query,
            k=k,
            filter=effective_filter,
            score_threshold=score_threshold,
        )
        return [
            MemoryEntry(
                id=chunk.id,
                content=chunk.content,
                metadata=chunk.metadata,
                score=chunk.score,
            )
            for chunk in chunks
        ]

    async def get(self, ids: Sequence[str]) -> list[MemoryEntry | None]:
        """Retrieve memory entries by ID, preserving input order (None if missing)."""
        if not ids:
            return []
        records = await self._vectorstore.get(ids)
        return [
            MemoryEntry(
                id=rec.id,
                content=rec.text or "",
                metadata=rec.metadata,
                score=None,
            )
            if rec is not None
            else None
            for rec in records
        ]

    async def update(
        self,
        id: str,
        content: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Re-embed and upsert an existing memory entry by ID."""
        if not isinstance(id, str) or not id.strip():
            raise ValueError("id must be a non-empty string.")
        return await self.add(
            content,
            id=id,
            metadata=metadata,
            user_id=user_id,
            session_id=session_id,
        )

    async def delete(self, ids: Sequence[str]) -> int:
        """Delete memory entries by ID, returning the number of deleted records."""
        if not ids:
            return 0
        return await self._vectorstore.delete(ids)
