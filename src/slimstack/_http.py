"""Shared async HTTP client lifecycle and header/sanitization helpers."""

from __future__ import annotations

import math
from typing import Any

import httpx


class _AsyncHTTPClientMixin:
    """Mixin for classes managing an optional external httpx.AsyncClient."""

    _client: httpx.AsyncClient
    _is_external_client: bool
    api_key: str | None

    async def aclose(self) -> None:
        """Close the underlying HTTP client if it was created internally."""
        if not self._is_external_client and self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def __aenter__(self) -> Any:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        await self.aclose()

    def _get_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _sanitize(self, text: str) -> str:
        if self.api_key and len(self.api_key.strip()) > 3 and self.api_key in text:
            return text.replace(self.api_key, "[REDACTED]")
        return text


def _validate_timeout(value: float | None, name: str) -> float | None:
    """Validate an optional positive finite timeout in seconds."""
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number or None.")
    return float(value)
