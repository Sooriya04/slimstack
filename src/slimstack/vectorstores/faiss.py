"""FAISS vector store adapter implementing the SlimStack VectorStore Protocol."""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from slimstack.vectorstores.base import (
    _VALID_METRICS,
    SearchResult,
    SimilarityMetric,
    VectorRecord,
    VectorStoreError,
    _matches_filter,
    _validate_delete_args,
    _validate_vector_values,
)


def _import_faiss() -> tuple[Any, Any]:
    try:
        import faiss
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "FAISSVectorStore requires 'faiss-cpu'. "
            "Install it with: uv add --optional faiss faiss-cpu"
        ) from exc
    return faiss, np


def _build_index(faiss: Any, dimensions: int, metric: SimilarityMetric) -> Any:
    base = faiss.IndexFlatL2(dimensions) if metric == "euclidean" else faiss.IndexFlatIP(dimensions)
    return faiss.IndexIDMap2(base)


def _distance_to_score(raw_dist: float, metric: SimilarityMetric) -> float:
    if metric == "cosine":
        return max(-1.0, min(1.0, float(raw_dist)))
    if metric == "euclidean":
        return -math.sqrt(max(0.0, float(raw_dist)))
    return float(raw_dist)


class FAISSVectorStore:
    """FAISS-backed vector store using IndexIDMap2 and a Python-sidecar record store."""

    def __init__(
        self,
        dimensions: int,
        metric: SimilarityMetric = "cosine",
    ) -> None:
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
            raise ValueError("dimensions must be a positive integer.")
        if metric not in _VALID_METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}; expected one of {sorted(_VALID_METRICS)}."
            )

        faiss, np = _import_faiss()
        self._faiss = faiss
        self._np = np
        self._dimensions = dimensions
        self._metric: SimilarityMetric = metric
        self._index = _build_index(faiss, dimensions, metric)
        self._records: dict[str, VectorRecord] = {}
        self._str_to_int: dict[str, int] = {}
        self._int_to_str: dict[int, str] = {}
        self._next_int_id: int = 0
        self._lock = threading.Lock()

    @property
    def dimensions(self) -> int:
        """Configured vector dimensionality."""
        return self._dimensions

    @property
    def metric(self) -> SimilarityMetric:
        """Configured similarity metric."""
        return self._metric

    def _to_matrix(self, vectors: Sequence[Sequence[float]]) -> Any:
        mat = self._np.asarray(vectors, dtype=self._np.float32)
        if not self._np.all(self._np.isfinite(mat)):
            raise ValueError("Vector elements must be finite (no NaN or Inf).")
        if self._metric == "cosine":
            norms = self._np.linalg.norm(mat, axis=1)
            if self._np.any(norms == 0.0):
                raise ValueError("Cosine similarity is undefined for zero-norm vectors.")
            self._faiss.normalize_L2(mat)
        return mat

    def _add_sync(self, records: Sequence[VectorRecord]) -> list[str]:
        if not records:
            return []

        for rec in records:
            if len(rec.vector) != self._dimensions:
                raise ValueError(
                    f"Vector dimension mismatch for record {rec.id!r}: "
                    f"expected {self._dimensions}, got {len(rec.vector)}."
                )

        # Deduplicate within the batch keeping the last occurrence (upsert semantics).
        deduped: dict[str, VectorRecord] = {}
        ordered_ids: list[str] = []
        for rec in records:
            deduped[rec.id] = rec
            ordered_ids.append(rec.id)

        unique_records = list(deduped.values())
        mat = self._to_matrix([r.vector for r in unique_records])

        with self._lock:
            try:
                old_int_ids = [
                    self._str_to_int[r.id]
                    for r in unique_records
                    if r.id in self._str_to_int
                ]
                if old_int_ids:
                    self._index.remove_ids(self._np.asarray(old_int_ids, dtype=self._np.int64))
                    for old_id in old_int_ids:
                        old_str = self._int_to_str.pop(old_id, None)
                        if old_str is not None:
                            self._str_to_int.pop(old_str, None)

                new_int_ids: list[int] = []
                for rec in unique_records:
                    int_id = self._next_int_id
                    self._next_int_id += 1
                    new_int_ids.append(int_id)

                int_arr = self._np.asarray(new_int_ids, dtype=self._np.int64)
                self._index.add_with_ids(mat, int_arr)

                for rec, int_id in zip(unique_records, new_int_ids, strict=True):
                    self._records[rec.id] = rec
                    self._str_to_int[rec.id] = int_id
                    self._int_to_str[int_id] = rec.id
            except Exception as exc:
                raise VectorStoreError(f"FAISS add failed: {exc}") from exc

        return ordered_ids

    async def add(self, records: Sequence[VectorRecord]) -> list[str]:
        """Insert or update records atomically."""
        return await asyncio.to_thread(self._add_sync, records)

    def _get_sync(self, ids: Sequence[str]) -> list[VectorRecord | None]:
        with self._lock:
            return [self._records.get(rec_id) for rec_id in ids]

    async def get(self, ids: Sequence[str]) -> list[VectorRecord | None]:
        """Retrieve records by ID in input order, returning None for missing IDs."""
        return await asyncio.to_thread(self._get_sync, ids)

    def _delete_sync(
        self,
        ids: Sequence[str] | None,
        flt: Mapping[str, Any] | None,
    ) -> int:
        unique_ids, validated_flt = _validate_delete_args(ids, flt)
        if unique_ids is not None and not unique_ids:
            return 0
        with self._lock:
            if unique_ids is not None:
                candidates = [
                    (rec_id, self._str_to_int[rec_id])
                    for rec_id in unique_ids
                    if rec_id in self._str_to_int
                ]
            else:
                candidates = list(self._str_to_int.items())
            to_remove = [
                (rec_id, int_id)
                for rec_id, int_id in candidates
                if validated_flt is None
                or _matches_filter(self._records[rec_id], validated_flt)
            ]
            if not to_remove:
                return 0
            try:
                int_arr = self._np.asarray([iid for _, iid in to_remove], dtype=self._np.int64)
                self._index.remove_ids(int_arr)
                for rec_id, iid in to_remove:
                    self._records.pop(rec_id, None)
                    self._str_to_int.pop(rec_id, None)
                    self._int_to_str.pop(iid, None)
            except Exception as exc:
                raise VectorStoreError(f"FAISS delete failed: {exc}") from exc
            return len(to_remove)

    async def delete(
        self,
        ids: Sequence[str] | None = None,
        *,
        filter: Mapping[str, Any] | None = None,
    ) -> int:
        """Idempotently delete records by ID and/or metadata filter."""
        return await asyncio.to_thread(self._delete_sync, ids, filter)

    def _search_sync(
        self,
        query_vector: Sequence[float],
        k: int,
        flt: Mapping[str, Any] | None,
    ) -> list[SearchResult]:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer.")

        query = _validate_vector_values(query_vector)
        if len(query) != self._dimensions:
            raise ValueError(
                f"Query vector dimension mismatch: expected {self._dimensions}, got {len(query)}."
            )

        q_mat = self._to_matrix([query])

        with self._lock:
            total = len(self._records)
            if total == 0:
                return []

            fetch_k = total if flt else min(k, total)
            try:
                dists, int_ids = self._index.search(q_mat, fetch_k)
            except Exception as exc:
                raise VectorStoreError(f"FAISS search failed: {exc}") from exc

            results: list[SearchResult] = []
            for raw_dist, int_id in zip(dists[0], int_ids[0], strict=True):
                if int_id == -1:
                    continue
                rec_id = self._int_to_str.get(int(int_id))
                if rec_id is None:
                    continue
                rec = self._records.get(rec_id)
                if rec is None:
                    continue
                if flt and not _matches_filter(rec, flt):
                    continue
                score = _distance_to_score(float(raw_dist), self._metric)
                results.append(SearchResult(record=rec, score=score))

            results.sort(key=lambda r: r.score, reverse=True)
            return results[:k]

    async def search(
        self,
        query_vector: Sequence[float],
        *,
        k: int = 5,
        filter: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Return up to k most similar records sorted by descending score."""
        return await asyncio.to_thread(self._search_sync, query_vector, k, filter)

    def save(self, path: str | Path) -> None:
        """Atomically persist the FAISS index and sidecar state to a directory."""
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        index_tmp = target / "index.faiss.tmp"
        state_tmp = target / "state.json.tmp"
        index_final = target / "index.faiss"
        state_final = target / "state.json"

        with self._lock:
            payload = {
                "dimensions": self._dimensions,
                "metric": self._metric,
                "next_int_id": self._next_int_id,
                "str_to_int": self._str_to_int,
                "records": [r.model_dump(mode="json") for r in self._records.values()],
            }
            try:
                self._faiss.write_index(self._index, str(index_tmp))
                state_tmp.write_text(json.dumps(payload), encoding="utf-8")
                os.replace(index_tmp, index_final)
                os.replace(state_tmp, state_final)
            except Exception as exc:
                index_tmp.unlink(missing_ok=True)
                state_tmp.unlink(missing_ok=True)
                raise VectorStoreError(f"Failed to save FAISSVectorStore: {exc}") from exc

    @classmethod
    def load(cls, path: str | Path) -> FAISSVectorStore:
        """Load and validate a persisted FAISSVectorStore from a directory."""
        target = Path(path)
        index_path = target / "index.faiss"
        state_path = target / "state.json"
        if not index_path.is_file() or not state_path.is_file():
            raise VectorStoreError(f"Missing FAISS persistence files in {str(target)!r}.")

        faiss, _ = _import_faiss()
        try:
            raw_state = json.loads(state_path.read_text(encoding="utf-8"))
            if not isinstance(raw_state, dict):
                raise VectorStoreError("Invalid state.json format.")
            dimensions = raw_state["dimensions"]
            metric = raw_state["metric"]
            next_int_id = raw_state["next_int_id"]
            str_to_int = raw_state["str_to_int"]
            raw_records = raw_state["records"]
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to parse state.json: {exc}") from exc

        store = cls(dimensions=dimensions, metric=metric)
        try:
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise VectorStoreError(f"Failed to read FAISS index: {exc}") from exc

        if index.d != dimensions:
            raise VectorStoreError(
                f"Persisted index dimensions ({index.d}) do not match state ({dimensions})."
            )
        if not isinstance(str_to_int, dict) or not isinstance(raw_records, list):
            raise VectorStoreError("Corrupted sidecar mappings in state.json.")
        if index.ntotal != len(raw_records) or len(str_to_int) != len(raw_records):
            raise VectorStoreError(
                "Inconsistent FAISS index count and sidecar record count."
            )

        try:
            records = {r.id: r for r in (VectorRecord.model_validate(item) for item in raw_records)}
            parsed_s2i = {str(k): int(v) for k, v in str_to_int.items()}
            parsed_i2s = {v: k for k, v in parsed_s2i.items()}
            if len(records) != len(raw_records) or len(parsed_i2s) != len(parsed_s2i):
                raise VectorStoreError("Duplicate IDs detected in persisted state.")
            if set(records.keys()) != set(parsed_s2i.keys()):
                raise VectorStoreError("Record IDs and ID mappings do not match.")
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to validate persisted records: {exc}") from exc

        store._index = index
        store._records = records
        store._str_to_int = parsed_s2i
        store._int_to_str = parsed_i2s
        store._next_int_id = int(next_int_id)
        return store
