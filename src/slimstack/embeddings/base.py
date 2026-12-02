"""Core provider-independent embedding contracts and validation utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable


class EmbeddingError(Exception):
    """Exception raised when an embedding operation fails or returns invalid output."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@runtime_checkable
class Embedder(Protocol):
    """Provider-independent async interface for text embedding backends."""

    @property
    def dimensions(self) -> int | None:
        """Expected embedding vector length, or None if unknown until first call."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search/query string into a dense float vector."""
        ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of document strings, preserving 1:1 input order."""
        ...


def _validate_text(text: Any, label: str = "Text") -> str:
    if not isinstance(text, str):
        raise ValueError(f"{label} must be a string, got {type(text).__name__}.")
    if not text.strip():
        raise ValueError(f"{label} must not be empty or whitespace-only.")
    return text


def _validate_texts(texts: Any) -> list[str]:
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise ValueError("texts must be a sequence of strings, not a single string or non-sequence.")
    return [_validate_text(item, label=f"texts[{i}]") for i, item in enumerate(texts)]


def _validate_vector(
    vector: Any,
    expected_dimensions: int | None = None,
) -> list[float]:
    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
        raise EmbeddingError("Embedding vector must be a sequence of numbers.")
    if len(vector) == 0:
        raise EmbeddingError("Embedding vector must not be empty.")

    result: list[float] = []
    for val in vector:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise EmbeddingError(
                f"Embedding vector elements must be numeric (not {type(val).__name__})."
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise EmbeddingError("Embedding vector elements must be finite (no NaN or Inf).")
        result.append(fval)

    if expected_dimensions is not None and len(result) != expected_dimensions:
        raise EmbeddingError(
            f"Expected embedding dimensions {expected_dimensions}, got {len(result)}."
        )
    return result


def _validate_vectors(
    vectors: Any,
    expected_count: int,
    expected_dimensions: int | None = None,
) -> list[list[float]]:
    if isinstance(vectors, (str, bytes)) or not isinstance(vectors, Sequence):
        raise EmbeddingError("Embedding output must be a sequence of vectors.")
    if len(vectors) != expected_count:
        raise EmbeddingError(
            f"Expected {expected_count} embedding vectors, got {len(vectors)}."
        )

    validated: list[list[float]] = []
    batch_dim = expected_dimensions
    for vec in vectors:
        norm_vec = _validate_vector(vec, expected_dimensions=batch_dim)
        if batch_dim is None:
            batch_dim = len(norm_vec)
        validated.append(norm_vec)
    return validated
