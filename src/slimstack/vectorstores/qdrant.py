"""Qdrant vector store adapter implementing the SlimStack VectorStore Protocol."""

from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from slimstack.vectorstores.base import (
    _VALID_METRICS,
    SearchResult,
    SimilarityMetric,
    VectorRecord,
    VectorStoreError,
    _matches_metadata,
    _validate_delete_args,
    _validate_vector_values,
)


def _import_qdrant() -> tuple[Any, Any]:
    try:
        from qdrant_client import AsyncQdrantClient, models
    except ImportError as exc:
        raise ImportError(
            "QdrantVectorStore requires 'qdrant-client'. "
            "Install it with: uv add --optional qdrant qdrant-client"
        ) from exc
    return AsyncQdrantClient, models


def _to_point_id(record_id: str) -> str:
    try:
        parsed = uuid.UUID(record_id)
        if str(parsed) == record_id.lower():
            return str(parsed)
    except ValueError:
        pass
    return str(uuid.uuid5(uuid.NAMESPACE_URL, record_id))


def _score_from_qdrant(raw_score: float, metric: SimilarityMetric) -> float:
    if metric == "cosine":
        return max(-1.0, min(1.0, float(raw_score)))
    if metric == "euclidean":
        return -float(raw_score)
    return float(raw_score)


def _build_filter(models: Any, flt: Mapping[str, Any] | None) -> Any:
    if not flt:
        return None
    conditions = []
    for key, val in flt.items():
        field_key = f"_slimstack_meta.{key}"
        if isinstance(val, (bool, str, int)):
            conditions.append(
                models.FieldCondition(key=field_key, match=models.MatchValue(value=val))
            )
        elif isinstance(val, float):
            if not math.isfinite(val):
                raise ValueError(f"Filter value for {key!r} must be finite.")
            conditions.append(
                models.FieldCondition(key=field_key, range=models.Range(gte=val, lte=val))
            )
        else:
            raise ValueError(
                f"Unsupported metadata filter value type for {key!r}: {type(val).__name__}."
            )
    return models.Filter(must=conditions)


class QdrantVectorStore:
    """Async Qdrant backend implementing VectorStore via AsyncQdrantClient."""

    def __init__(
        self,
        collection_name: str = "slimstack",
        *,
        path: str | Path | None = None,
        url: str | None = None,
        api_key: str | None = None,
        location: str | None = None,
        client: Any | None = None,
        dimensions: int | None = None,
        metric: SimilarityMetric = "cosine",
    ) -> None:
        AsyncQdrantClient, models = _import_qdrant()

        if not collection_name or not isinstance(collection_name, str):
            raise ValueError("collection_name must be a non-empty string.")
        if dimensions is not None:
            if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
                raise ValueError("dimensions must be a positive integer or None.")
        if metric not in _VALID_METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}; expected one of {sorted(_VALID_METRICS)}."
            )

        if client is not None and any(x is not None for x in (path, url, api_key, location)):
            raise ValueError("Cannot pass 'client' together with path, url, api_key, or location.")
        if path is not None and (url is not None or location is not None):
            raise ValueError("Cannot pass 'path' together with 'url' or 'location'.")
        if url is not None and location is not None:
            raise ValueError("Cannot pass 'url' together with 'location'.")

        self._models = models
        self._collection_name = collection_name
        self._dimensions: int | None = dimensions
        self._metric: SimilarityMetric = metric
        self._is_external_client = client is not None
        self._init_lock = asyncio.Lock()
        self._collection_ready = False

        self._distance_map = {
            "cosine": models.Distance.COSINE,
            "dot": models.Distance.DOT,
            "euclidean": models.Distance.EUCLID,
        }

        if client is not None:
            self._client = client
        elif path is not None:
            self._client = AsyncQdrantClient(path=str(path))
        elif url is not None:
            self._client = AsyncQdrantClient(url=url, api_key=api_key)
        elif location is not None:
            self._client = AsyncQdrantClient(location=location)
        else:
            self._client = AsyncQdrantClient(location=":memory:")

    @property
    def dimensions(self) -> int | None:
        """Expected vector dimensionality, or None if not yet locked."""
        return self._dimensions

    @property
    def metric(self) -> SimilarityMetric:
        """Configured similarity metric."""
        return self._metric

    async def aclose(self) -> None:
        """Close the underlying AsyncQdrantClient if internally owned."""
        if not self._is_external_client and self._client is not None:
            await self._client.close()

    async def __aenter__(self) -> QdrantVectorStore:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()

    async def _ensure_collection(self, dim: int | None) -> bool:
        """Ensure collection exists and matches dimensions/metric. Returns False if missing and dim is None."""
        async with self._init_lock:
            if self._collection_ready:
                if dim is not None and self._dimensions is not None and dim != self._dimensions:
                    raise ValueError(
                        f"Vector dimension mismatch: expected {self._dimensions}, got {dim}."
                    )
                return True

            try:
                exists = await self._client.collection_exists(self._collection_name)
                if not exists:
                    if dim is None:
                        return False
                    await self._client.create_collection(
                        collection_name=self._collection_name,
                        vectors_config=self._models.VectorParams(
                            size=dim,
                            distance=self._distance_map[self._metric],
                        ),
                    )
                    self._dimensions = dim
                    self._collection_ready = True
                    return True

                info = await self._client.get_collection(self._collection_name)
                vectors_cfg = info.config.params.vectors
                existing_size = getattr(vectors_cfg, "size", None)
                existing_dist = getattr(vectors_cfg, "distance", None)
                expected_dist = self._distance_map[self._metric]

                if existing_dist != expected_dist:
                    raise VectorStoreError(
                        f"Existing collection {self._collection_name!r} uses distance "
                        f"{existing_dist}, expected {expected_dist}."
                    )
                if self._dimensions is not None and existing_size != self._dimensions:
                    raise VectorStoreError(
                        f"Existing collection {self._collection_name!r} has dimensions "
                        f"{existing_size}, expected {self._dimensions}."
                    )
                if dim is not None and existing_size is not None and dim != existing_size:
                    raise ValueError(
                        f"Vector dimension mismatch: expected {existing_size}, got {dim}."
                    )
                if self._dimensions is None and existing_size is not None:
                    self._dimensions = existing_size

                self._collection_ready = True
                return True
            except (VectorStoreError, ValueError):
                raise
            except Exception as exc:
                raise VectorStoreError(f"Qdrant collection initialization failed: {exc}") from exc

    async def add(self, records: Sequence[VectorRecord]) -> list[str]:
        """Upsert records into Qdrant, locking dimensions on first insert if unset."""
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
            if self._metric == "cosine" and math.fsum(x * x for x in rec.vector) == 0.0:
                raise ValueError("Cosine similarity is undefined for zero-norm vectors.")

        assert target_dim is not None
        await self._ensure_collection(target_dim)

        deduped: dict[str, VectorRecord] = {}
        ordered_ids: list[str] = []
        for rec in records:
            deduped[rec.id] = rec
            ordered_ids.append(rec.id)

        unique_records = list(deduped.values())
        point_ids = [_to_point_id(r.id) for r in unique_records]

        try:
            existing = await self._client.retrieve(
                collection_name=self._collection_name,
                ids=point_ids,
                with_payload=True,
                with_vectors=False,
            )
            for pt in existing:
                payload = pt.payload or {}
                orig_id = payload.get("_slimstack_id")
                matching = [r.id for r in unique_records if _to_point_id(r.id) == str(pt.id)]
                if orig_id is not None and matching and orig_id not in matching:
                    raise VectorStoreError(
                        f"UUIDv5 ID mapping collision between {orig_id!r} and {matching[0]!r}."
                    )

            points = [
                self._models.PointStruct(
                    id=_to_point_id(rec.id),
                    vector=rec.vector,
                    payload={
                        "_slimstack_id": rec.id,
                        "_slimstack_text": rec.text,
                        "_slimstack_meta": dict(rec.metadata),
                    },
                )
                for rec in unique_records
            ]
            await self._client.upsert(collection_name=self._collection_name, points=points)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Qdrant upsert failed: {exc}") from exc

        return ordered_ids

    async def get(self, ids: Sequence[str]) -> list[VectorRecord | None]:
        """Retrieve records by ID in input order, returning None for missing IDs."""
        if not ids:
            return []

        ready = await self._ensure_collection(self._dimensions)
        if not ready:
            return [None for _ in ids]

        unique_ids = list(dict.fromkeys(ids))
        point_ids = [_to_point_id(rec_id) for rec_id in unique_ids]
        try:
            points = await self._client.retrieve(
                collection_name=self._collection_name,
                ids=point_ids,
                with_payload=True,
                with_vectors=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Qdrant retrieve failed: {exc}") from exc

        by_id: dict[str, VectorRecord] = {}
        for pt in points:
            payload = pt.payload or {}
            orig_id = payload.get("_slimstack_id", str(pt.id))
            text = payload.get("_slimstack_text")
            meta = payload.get("_slimstack_meta") or {}
            vec = list(pt.vector) if pt.vector is not None else []
            by_id[orig_id] = VectorRecord(id=orig_id, vector=vec, text=text, metadata=meta)

        return [by_id.get(rec_id) for rec_id in ids]

    async def delete(
        self,
        ids: Sequence[str] | None = None,
        *,
        filter: Mapping[str, Any] | None = None,
    ) -> int:
        """Idempotently delete records by ID and/or metadata filter."""
        unique_ids, flt = _validate_delete_args(ids, filter)
        q_filter = _build_filter(self._models, flt)
        if unique_ids is not None and not unique_ids:
            return 0

        ready = await self._ensure_collection(self._dimensions)
        if not ready:
            return 0

        try:
            if unique_ids is not None:
                point_ids = [_to_point_id(rec_id) for rec_id in unique_ids]
                existing = await self._client.retrieve(
                    collection_name=self._collection_name,
                    ids=point_ids,
                    with_payload=flt is not None,
                    with_vectors=False,
                )
                found_ids = [
                    str(pt.id)
                    for pt in existing
                    if flt is None
                    or _matches_metadata(
                        (pt.payload or {}).get("_slimstack_meta") or {}, flt
                    )
                ]
            else:
                found_ids = []
                next_offset: Any = None
                while True:
                    points, next_offset = await self._client.scroll(
                        collection_name=self._collection_name,
                        scroll_filter=q_filter,
                        limit=256,
                        offset=next_offset,
                        with_payload=False,
                        with_vectors=False,
                    )
                    found_ids.extend(str(pt.id) for pt in points)
                    if next_offset is None:
                        break

            if not found_ids:
                return 0
            await self._client.delete(
                collection_name=self._collection_name,
                points_selector=self._models.PointIdsList(points=found_ids),
            )
            return len(found_ids)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant delete failed: {exc}") from exc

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
        if self._metric == "cosine" and math.fsum(x * x for x in query) == 0.0:
            raise ValueError("Cosine similarity is undefined for zero-norm vectors.")

        ready = await self._ensure_collection(self._dimensions)
        if not ready:
            return []

        if self._dimensions is not None and len(query) != self._dimensions:
            raise ValueError(
                f"Query vector dimension mismatch: expected {self._dimensions}, got {len(query)}."
            )

        q_filter = _build_filter(self._models, filter)
        try:
            resp = await self._client.query_points(
                collection_name=self._collection_name,
                query=query,
                limit=k,
                query_filter=q_filter,
                with_payload=True,
                with_vectors=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Qdrant query_points failed: {exc}") from exc

        results: list[SearchResult] = []
        for pt in resp.points:
            payload = pt.payload or {}
            orig_id = payload.get("_slimstack_id", str(pt.id))
            text = payload.get("_slimstack_text")
            meta = payload.get("_slimstack_meta") or {}
            vec = list(pt.vector) if pt.vector is not None else []
            score = _score_from_qdrant(float(pt.score), self._metric)
            results.append(
                SearchResult(
                    record=VectorRecord(id=orig_id, vector=vec, text=text, metadata=meta),
                    score=score,
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results
