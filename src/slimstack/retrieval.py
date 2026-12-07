"""Minimal async retrieval orchestration composing Embedder and VectorStore."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from slimstack.embeddings.base import Embedder
from slimstack.types.documents import Chunk, Document
from slimstack.vectorstores.base import VectorRecord, VectorStore


class RetrievedChunk(BaseModel):
    """A retrieved text segment with similarity score and metadata."""

    model_config = ConfigDict(frozen=True)

    id: str
    content: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("metadata", mode="after")
    @classmethod
    def _copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return dict(value)


class Retrieval:
    """Composes an Embedder and a VectorStore for async ingestion and search."""

    def __init__(self, embedder: Embedder, vectorstore: VectorStore) -> None:
        if not isinstance(embedder, Embedder):
            raise TypeError("embedder must satisfy the Embedder protocol.")
        if not isinstance(vectorstore, VectorStore):
            raise TypeError("vectorstore must satisfy the VectorStore protocol.")

        if (
            embedder.dimensions is not None
            and vectorstore.dimensions is not None
            and embedder.dimensions != vectorstore.dimensions
        ):
            raise ValueError(
                f"Embedder dimensions ({embedder.dimensions}) do not match "
                f"VectorStore dimensions ({vectorstore.dimensions})."
            )

        self._embedder = embedder
        self._vectorstore = vectorstore

    async def ingest(self, items: Sequence[Document | Chunk]) -> list[str]:
        """Embed Document/Chunk items (reusing pre-computed Chunk embeddings) and store them."""
        if not items:
            return []

        to_embed_indices: list[int] = []
        to_embed_texts: list[str] = []
        vectors: list[list[float] | None] = [None] * len(items)

        for i, item in enumerate(items):
            if not isinstance(item, (Document, Chunk)):
                raise TypeError(
                    f"items[{i}] must be Document or Chunk, got {type(item).__name__}."
                )
            if not item.content.strip():
                raise ValueError(f"items[{i}].content must not be empty or whitespace-only.")
            if isinstance(item, Chunk) and item.embedding is not None:
                vectors[i] = item.embedding
            else:
                to_embed_indices.append(i)
                to_embed_texts.append(item.content)

        if to_embed_texts:
            embedded = await self._embedder.embed_documents(to_embed_texts)
            if len(embedded) != len(to_embed_texts):
                raise ValueError(
                    f"Embedder returned {len(embedded)} vectors for {len(to_embed_texts)} items."
                )
            for idx, vec in zip(to_embed_indices, embedded, strict=True):
                vectors[idx] = vec

        records = [
            VectorRecord(
                id=item.id,
                vector=vec,  # type: ignore[arg-type]
                text=item.content,
                metadata=item.metadata,
            )
            for item, vec in zip(items, vectors, strict=True)
        ]
        return await self._vectorstore.add(records)

    async def search(
        self,
        query: str,
        *,
        k: int = 5,
        filter: Mapping[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Embed a query string and return up to k matching RetrievedChunk objects."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer.")
        if score_threshold is not None:
            if (
                isinstance(score_threshold, bool)
                or not isinstance(score_threshold, (int, float))
                or not math.isfinite(score_threshold)
            ):
                raise ValueError("score_threshold must be a finite number or None.")

        query_vector = await self._embedder.embed_query(query)
        hits = await self._vectorstore.search(query_vector, k=k, filter=filter)
        return [
            RetrievedChunk(
                id=hit.record.id,
                content=hit.record.text or "",
                score=hit.score,
                metadata=hit.record.metadata,
            )
            for hit in hits
            if score_threshold is None or hit.score >= score_threshold
        ]
