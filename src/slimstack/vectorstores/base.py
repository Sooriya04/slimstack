"""Core provider-independent vector store contracts and similarity math."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator
from uuid6 import uuid7

SimilarityMetric = Literal["cosine", "dot", "euclidean"]
_VALID_METRICS: frozenset[str] = frozenset({"cosine", "dot", "euclidean"})


class VectorStoreError(Exception):
    """Exception raised when a vector store operation fails."""


def _validate_vector_values(vector: Sequence[float]) -> list[float]:
    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
        raise ValueError("vector must be a sequence of numbers.")
    if len(vector) == 0:
        raise ValueError("vector must not be empty.")

    result: list[float] = []
    for val in vector:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"vector elements must be numeric (not {type(val).__name__})."
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError("vector elements must be finite (no NaN or Inf).")
        result.append(fval)
    return result


class VectorRecord(BaseModel):
    """A stored vector record with optional text and metadata."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid7()))
    vector: list[float]
    text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("vector", mode="before")
    @classmethod
    def _validate_vector(cls, value: Any) -> list[float]:
        return _validate_vector_values(value)

    @field_validator("metadata", mode="after")
    @classmethod
    def _copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return dict(value)


class SearchResult(BaseModel):
    """A single similarity search hit with its score."""

    model_config = ConfigDict(frozen=True)

    record: VectorRecord
    score: float

    @field_validator("score", mode="after")
    @classmethod
    def _validate_score(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("score must be finite (no NaN or Inf).")
        return value


@runtime_checkable
class VectorStore(Protocol):
    """Provider-independent async interface for vector storage and search."""

    @property
    def dimensions(self) -> int | None:
        """Expected vector dimensionality, or None if not yet locked."""
        ...

    async def add(self, records: Sequence[VectorRecord]) -> list[str]:
        """Insert or update records, returning their IDs in input order."""
        ...

    async def get(self, ids: Sequence[str]) -> list[VectorRecord | None]:
        """Retrieve records by ID, preserving input order (None if missing)."""
        ...

    async def delete(
        self,
        ids: Sequence[str] | None = None,
        *,
        filter: Mapping[str, Any] | None = None,
    ) -> int:
        """Delete records by ID and/or exact metadata filter, returning deleted count."""
        ...

    async def search(
        self,
        query_vector: Sequence[float],
        *,
        k: int = 5,
        filter: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Return up to k records most similar to query_vector, sorted descending."""
        ...


def _validate_delete_args(
    ids: Sequence[str] | None,
    flt: Mapping[str, Any] | None,
) -> tuple[list[str] | None, Mapping[str, Any] | None]:
    if ids is None and flt is None:
        raise ValueError("Must specify 'ids' or 'filter' when calling delete().")
    if isinstance(ids, (str, bytes)):
        raise TypeError("ids must be a sequence of record ID strings, not str or bytes.")
    if flt is not None:
        if not isinstance(flt, Mapping):
            raise TypeError("filter must be a Mapping or None.")
        if not flt:
            raise ValueError("filter must not be empty.")
    unique_ids = list(dict.fromkeys(ids)) if ids is not None else None
    return unique_ids, flt


def _matches_metadata(meta: Mapping[str, Any], flt: Mapping[str, Any]) -> bool:
    for key, expected in flt.items():
        if key not in meta or meta[key] != expected:
            return False
    return True


def _matches_filter(record: VectorRecord, flt: Mapping[str, Any]) -> bool:
    return _matches_metadata(record.metadata, flt)


def compute_similarity(
    a: Sequence[float],
    b: Sequence[float],
    metric: SimilarityMetric = "cosine",
) -> float:
    """Compute similarity between two equal-length vectors (higher is more similar)."""
    if len(a) != len(b):
        raise ValueError(
            f"Vector dimensions must match: got {len(a)} and {len(b)}."
        )
    if len(a) == 0:
        raise ValueError("Vectors must not be empty.")
    if metric not in _VALID_METRICS:
        raise ValueError(
            f"Unsupported metric {metric!r}; expected one of {sorted(_VALID_METRICS)}."
        )

    if metric == "dot":
        score = math.fsum(x * y for x, y in zip(a, b, strict=True))
    elif metric == "euclidean":
        sq_dist = math.fsum((x - y) ** 2 for x, y in zip(a, b, strict=True))
        score = -math.sqrt(sq_dist)
    else:  # cosine
        norm_a = math.sqrt(math.fsum(x * x for x in a))
        norm_b = math.sqrt(math.fsum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            raise ValueError("Cosine similarity is undefined for zero-norm vectors.")
        dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
        # Clamp to [-1.0, 1.0] to guard against floating-point overshoot.
        score = max(-1.0, min(1.0, dot / (norm_a * norm_b)))

    if not math.isfinite(score):
        raise VectorStoreError("Computed similarity score is not finite.")
    return score
