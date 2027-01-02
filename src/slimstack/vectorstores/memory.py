"""Pure-Python in-memory vector store implementation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from slimstack.vectorstores.base import (
    _VALID_METRICS,
    SearchResult,
    SimilarityMetric,
    VectorRecord,
    _matches_filter,
    _validate_delete_args,
    _validate_vector_values,
    compute_similarity,
)


class InMemoryVectorStore:
    """In-memory vector store using linear scan and standard-library math."""

    def __init__(
        self,
        dimensions: int | None = None,
        metric: SimilarityMetric = "cosine",
    ) -> None:
        if dimensions is not None:
            if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
                raise ValueError("dimensions must be a positive integer or None.")
        if metric not in _VALID_METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}; expected one of {sorted(_VALID_METRICS)}."
            )
        self._dimensions: int | None = dimensions
        self._metric: SimilarityMetric = metric
        self._records: dict[str, VectorRecord] = {}

    @property
    def dimensions(self) -> int | None:
        """Expected vector dimensionality, or None if not yet locked."""
        return self._dimensions

    @property
    def metric(self) -> SimilarityMetric:
        """Configured similarity metric."""
        return self._metric

    async def add(self, records: Sequence[VectorRecord]) -> list[str]:
        """Insert or update records, locking dimensions on first insert if unset."""
        if not records:
            return []

        target_dim = self._dimensions
        for rec in records:
            vec_len = len(rec.vector)
            if target_dim is None:
                target_dim = vec_len
            elif vec_len != target_dim:
                raise ValueError(
                    f"Vector dimension mismatch for record {rec.id!r}: "
                    f"expected {target_dim}, got {vec_len}."
                )

        self._dimensions = target_dim
        ids: list[str] = []
        for rec in records:
            self._records[rec.id] = rec
            ids.append(rec.id)
        return ids

    async def get(self, ids: Sequence[str]) -> list[VectorRecord | None]:
        """Retrieve records by ID in input order, returning None for missing IDs."""
        return [self._records.get(rec_id) for rec_id in ids]

    async def delete(
        self,
        ids: Sequence[str] | None = None,
        *,
        filter: Mapping[str, Any] | None = None,
    ) -> int:
        """Delete records by ID and/or metadata filter, returning deleted count."""
        unique_ids, flt = _validate_delete_args(ids, filter)
        if unique_ids is not None and not unique_ids:
            return 0
        if unique_ids is not None:
            target_ids = [rid for rid in unique_ids if rid in self._records]
        else:
            target_ids = list(self._records)
        to_delete = [
            rid
            for rid in target_ids
            if flt is None or _matches_filter(self._records[rid], flt)
        ]
        for rid in to_delete:
            del self._records[rid]
        return len(to_delete)

    async def search(
        self,
        query_vector: Sequence[float],
        *,
        k: int = 5,
        filter: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Return up to k most similar records sorted by descending score."""
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer.")

        query = _validate_vector_values(query_vector)
        if self._dimensions is not None and len(query) != self._dimensions:
            raise ValueError(
                f"Query vector dimension mismatch: expected {self._dimensions}, got {len(query)}."
            )

        if not self._records:
            return []

        results: list[SearchResult] = []
        for rec in self._records.values():
            if filter and not _matches_filter(rec, filter):
                continue
            score = compute_similarity(query, rec.vector, metric=self._metric)
            results.append(SearchResult(record=rec, score=score))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]
