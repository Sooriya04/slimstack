"""Chroma vector store adapter implementing the SlimStack VectorStore Protocol."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from slimstack.vectorstores.base import (
    _VALID_METRICS,
    SearchResult,
    SimilarityMetric,
    VectorRecord,
    VectorStoreError,
    _validate_delete_args,
    _validate_vector_values,
)

_CHROMA_SPACE_MAP: dict[SimilarityMetric, str] = {
    "cosine": "cosine",
    "dot": "ip",
    "euclidean": "l2",
}


def _distance_to_score(distance: float, metric: SimilarityMetric) -> float:
    if metric == "cosine":
        return max(-1.0, min(1.0, 1.0 - float(distance)))
    if metric == "euclidean":
        return -math.sqrt(max(0.0, float(distance)))
    return 1.0 - float(distance)


def _build_where(flt: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not flt:
        return None
    items = [{k: v} for k, v in flt.items()]
    if len(items) == 1:
        return items[0]
    return {"$and": items}


class ChromaVectorStore:
    """Persistent or ephemeral Chroma backend implementing VectorStore."""

    def __init__(
        self,
        collection_name: str = "slimstack",
        *,
        path: str | Path | None = None,
        client: Any | None = None,
        dimensions: int | None = None,
        metric: SimilarityMetric = "cosine",
        collection_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "ChromaVectorStore requires 'chromadb'. "
                "Install it with: pip install slimstack[chroma]"
            ) from exc

        if not collection_name or not isinstance(collection_name, str):
            raise ValueError("collection_name must be a non-empty string.")
        if dimensions is not None:
            if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
                raise ValueError("dimensions must be a positive integer or None.")
        if metric not in _VALID_METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}; expected one of {sorted(_VALID_METRICS)}."
            )

        self._dimensions: int | None = dimensions
        self._metric: SimilarityMetric = metric
        self._dim_lock = asyncio.Lock()

        try:
            if client is not None:
                self._client = client
            elif path is not None:
                self._client = chromadb.PersistentClient(path=str(path))
            else:
                self._client = chromadb.EphemeralClient()

            meta: dict[str, Any] = dict(collection_metadata) if collection_metadata else {}
            meta.setdefault("hnsw:space", _CHROMA_SPACE_MAP[metric])

            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata=meta,
                embedding_function=None,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize Chroma collection: {exc}") from exc

    @property
    def dimensions(self) -> int | None:
        """Expected vector dimensionality, or None if not yet locked."""
        return self._dimensions

    @property
    def metric(self) -> SimilarityMetric:
        """Configured similarity metric."""
        return self._metric

    async def add(self, records: Sequence[VectorRecord]) -> list[str]:
        """Upsert records into Chroma, locking dimensions on first insert if unset."""
        if not records:
            return []

        async with self._dim_lock:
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

            # Deduplicate within the same batch keeping the last occurrence (upsert semantics).
            deduped: dict[str, VectorRecord] = {}
            ordered_ids: list[str] = []
            for rec in records:
                deduped[rec.id] = rec
                ordered_ids.append(rec.id)

            unique_records = list(deduped.values())
            ids = [r.id for r in unique_records]
            embeddings = [r.vector for r in unique_records]
            docs_arg: list[str | None] | None = (
                None if all(r.text is None for r in unique_records) else [r.text for r in unique_records]
            )
            metas_arg: list[dict[str, Any]] | None = (
                None if all(not r.metadata for r in unique_records) else [dict(r.metadata) for r in unique_records]
            )

            try:
                await asyncio.to_thread(
                    self._collection.upsert,
                    ids=ids,
                    embeddings=embeddings,
                    documents=docs_arg,
                    metadatas=metas_arg,
                )
            except Exception as exc:
                raise VectorStoreError(f"Chroma upsert failed: {exc}") from exc

            self._dimensions = target_dim
            return ordered_ids

    async def get(self, ids: Sequence[str]) -> list[VectorRecord | None]:
        """Retrieve records by ID in input order, returning None for missing IDs."""
        if not ids:
            return []

        unique_ids = list(dict.fromkeys(ids))
        try:
            res = await asyncio.to_thread(
                self._collection.get,
                ids=unique_ids,
                include=["embeddings", "documents", "metadatas"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Chroma get failed: {exc}") from exc

        by_id: dict[str, VectorRecord] = {}
        res_ids = res.get("ids") or []
        res_embs = res.get("embeddings")
        res_docs = res.get("documents")
        res_metas = res.get("metadatas")

        for i, rec_id in enumerate(res_ids):
            vec = list(res_embs[i]) if res_embs is not None else []
            text = res_docs[i] if res_docs is not None else None
            meta = dict(res_metas[i]) if res_metas is not None and res_metas[i] is not None else {}
            by_id[rec_id] = VectorRecord(id=rec_id, vector=vec, text=text, metadata=meta)

        return [by_id.get(rec_id) for rec_id in ids]

    async def delete(
        self,
        ids: Sequence[str] | None = None,
        *,
        filter: Mapping[str, Any] | None = None,
    ) -> int:
        """Idempotently delete records by ID and/or metadata filter."""
        unique_ids, flt = _validate_delete_args(ids, filter)
        if unique_ids is not None and not unique_ids:
            return 0

        get_kwargs: dict[str, Any] = {"include": []}
        if unique_ids is not None:
            get_kwargs["ids"] = unique_ids
        if flt is not None:
            get_kwargs["where"] = _build_where(flt)

        try:
            existing = await asyncio.to_thread(self._collection.get, **get_kwargs)
            found_ids = existing.get("ids") or []
            if not found_ids:
                return 0
            await asyncio.to_thread(self._collection.delete, ids=found_ids)
            return len(found_ids)
        except Exception as exc:
            raise VectorStoreError(f"Chroma delete failed: {exc}") from exc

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
        if self._metric == "cosine" and math.fsum(x * x for x in query) == 0.0:
            raise ValueError("Cosine similarity is undefined for zero-norm vectors.")

        try:
            total = await asyncio.to_thread(self._collection.count)
            if total == 0:
                return []

            n_results = min(k, total)
            res = await asyncio.to_thread(
                self._collection.query,
                query_embeddings=[query],
                n_results=n_results,
                where=_build_where(filter),
                include=["embeddings", "documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Chroma query failed: {exc}") from exc

        ids_list = (res.get("ids") or [[]])[0]
        embs_list = (res.get("embeddings") or [[]])[0]
        docs_list = (res.get("documents") or [[]])[0]
        metas_list = (res.get("metadatas") or [[]])[0]
        dists_list = (res.get("distances") or [[]])[0]

        results: list[SearchResult] = []
        for i, rec_id in enumerate(ids_list):
            vec = list(embs_list[i])
            text = docs_list[i] if docs_list else None
            meta = dict(metas_list[i]) if metas_list and metas_list[i] is not None else {}
            score = _distance_to_score(dists_list[i], self._metric)
            results.append(
                SearchResult(
                    record=VectorRecord(id=rec_id, vector=vec, text=text, metadata=meta),
                    score=score,
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results
