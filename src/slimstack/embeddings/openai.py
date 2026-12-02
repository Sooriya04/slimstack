"""OpenAI-compatible /v1/embeddings adapter for SlimStack."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import httpx

from slimstack._http import _AsyncHTTPClientMixin
from slimstack.embeddings.base import (
    EmbeddingError,
    _validate_text,
    _validate_texts,
    _validate_vectors,
)


class OpenAIEmbeddings(_AsyncHTTPClientMixin):
    """Async client for OpenAI-compatible /v1/embeddings endpoints."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        dimensions: int | None = None,
        batch_size: int | None = None,
        timeout: float | httpx.Timeout | None = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("A non-empty model name must be provided.")
        if dimensions is not None and (isinstance(dimensions, bool) or dimensions <= 0):
            raise ValueError("dimensions must be a positive integer.")
        if batch_size is not None and (isinstance(batch_size, bool) or batch_size <= 0):
            raise ValueError("batch_size must be a positive integer.")

        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self._dimensions = dimensions
        self._explicit_dimensions = dimensions is not None
        self.batch_size = batch_size
        self.timeout = timeout
        self._is_external_client = client is not None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    @property
    def dimensions(self) -> int | None:
        """Configured or discovered embedding vector dimensionality."""
        return self._dimensions

    def _parse_response(self, payload: Any, expected_count: int) -> list[list[float]]:
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise EmbeddingError("Malformed embedding response: missing 'data' list.")

        data = payload["data"]
        ordered: dict[int, Any] = {}
        for item in data:
            if not isinstance(item, dict):
                raise EmbeddingError("Malformed embedding response: item must be an object.")
            idx = item.get("index")
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise EmbeddingError("Malformed embedding response: missing integer 'index'.")
            if idx < 0 or idx >= expected_count:
                raise EmbeddingError(f"Embedding response index {idx} out of range [0, {expected_count}).")
            if idx in ordered:
                raise EmbeddingError(f"Duplicate embedding response index: {idx}.")
            ordered[idx] = item.get("embedding")

        if len(ordered) != expected_count:
            raise EmbeddingError(
                f"Expected {expected_count} embedding items, got {len(ordered)}."
            )

        raw_vectors = [ordered[i] for i in range(expected_count)]
        vectors = _validate_vectors(
            raw_vectors,
            expected_count=expected_count,
            expected_dimensions=self._dimensions,
        )
        if self._dimensions is None and vectors:
            self._dimensions = len(vectors[0])
        return vectors

    async def _request_embeddings(self, inputs: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self.model, "input": inputs}
        if self._explicit_dimensions and self._dimensions is not None:
            payload["dimensions"] = self._dimensions

        url = f"{self.base_url}/embeddings"
        try:
            response = await self._client.post(
                url,
                headers=self._get_headers(),
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise EmbeddingError(self._sanitize(f"Embedding request timed out: {exc}")) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingError(self._sanitize(f"Embedding HTTP error: {exc}")) from exc

        if response.status_code >= 400:
            body_preview = self._sanitize(response.text[:500])
            raise EmbeddingError(
                f"Embedding request failed with status {response.status_code}: {body_preview}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise EmbeddingError("Invalid JSON in embedding response.") from exc

        return self._parse_response(data, expected_count=len(inputs))

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query string into a dense float vector."""
        validated = _validate_text(text, label="Query text")
        vectors = await self._request_embeddings([validated])
        return vectors[0]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of document strings, preserving 1:1 input order."""
        validated = _validate_texts(texts)
        if not validated:
            return []
        if self.batch_size is None or len(validated) <= self.batch_size:
            return await self._request_embeddings(validated)

        results: list[list[float]] = []
        for start in range(0, len(validated), self.batch_size):
            batch = validated[start : start + self.batch_size]
            results.extend(await self._request_embeddings(batch))
        return results
