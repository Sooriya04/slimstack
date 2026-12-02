"""Tests for core embedding contracts and validation utilities."""

from collections.abc import Sequence

import pytest

import slimstack
from slimstack.embeddings import Embedder, EmbeddingError
from slimstack.embeddings.base import (
    _validate_text,
    _validate_texts,
    _validate_vector,
    _validate_vectors,
)


class _DummyEmbedder:
    @property
    def dimensions(self) -> int | None:
        return 3

    async def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class _IncompleteEmbedder:
    @property
    def dimensions(self) -> int | None:
        return None

    async def embed_query(self, text: str) -> list[float]:
        return [0.1]


def test_top_level_exports() -> None:
    assert slimstack.Embedder is Embedder
    assert slimstack.EmbeddingError is EmbeddingError


def test_protocol_structural_typing() -> None:
    dummy = _DummyEmbedder()
    assert isinstance(dummy, Embedder)
    assert not isinstance(_IncompleteEmbedder(), Embedder)


def test_error_contract() -> None:
    err_default = EmbeddingError("boom")
    assert str(err_default) == "boom"
    assert err_default.status_code is None

    err_status = EmbeddingError("rate limited", status_code=429)
    assert str(err_status) == "rate limited"
    assert err_status.status_code == 429


def test_validate_text_valid_and_invalid() -> None:
    assert _validate_text("hello world") == "hello world"

    with pytest.raises(ValueError):
        _validate_text("")
    with pytest.raises(ValueError):
        _validate_text("   \t\n ")
    with pytest.raises(ValueError):
        _validate_text(123)


def test_validate_texts_valid_empty_and_invalid() -> None:
    assert _validate_texts(["a", "b"]) == ["a", "b"]
    assert _validate_texts(("a", "b")) == ["a", "b"]
    assert _validate_texts([]) == []

    with pytest.raises(ValueError):
        _validate_texts("not a sequence of docs")
    with pytest.raises(ValueError):
        _validate_texts(b"bytes")
    with pytest.raises(ValueError):
        _validate_texts(123)
    with pytest.raises(ValueError):
        _validate_texts(["valid", ""])
    with pytest.raises(ValueError):
        _validate_texts(["valid", "   "])


def test_validate_vector_valid_and_invalid() -> None:
    assert _validate_vector([1, 2.5, 3]) == [1.0, 2.5, 3.0]
    assert _validate_vector([0.1, 0.2], expected_dimensions=2) == [0.1, 0.2]

    with pytest.raises(EmbeddingError):
        _validate_vector([])
    with pytest.raises(EmbeddingError):
        _validate_vector([float("nan")])
    with pytest.raises(EmbeddingError):
        _validate_vector([float("inf")])
    with pytest.raises(EmbeddingError):
        _validate_vector([float("-inf")])
    with pytest.raises(EmbeddingError):
        _validate_vector([True, 1.0])
    with pytest.raises(EmbeddingError):
        _validate_vector(["0.1"])
    with pytest.raises(EmbeddingError):
        _validate_vector([0.1, 0.2], expected_dimensions=3)


def test_validate_vectors_batch_and_mismatches() -> None:
    assert _validate_vectors([], expected_count=0) == []
    assert _validate_vectors([[1, 2], [3.0, 4.0]], expected_count=2) == [
        [1.0, 2.0],
        [3.0, 4.0],
    ]

    with pytest.raises(EmbeddingError):
        _validate_vectors([[0.1, 0.2]], expected_count=2)
    with pytest.raises(EmbeddingError):
        _validate_vectors([[0.1, 0.2], [0.1, 0.2, 0.3]], expected_count=2)
    with pytest.raises(EmbeddingError):
        _validate_vectors([[0.1, 0.2]], expected_count=1, expected_dimensions=3)


class _CustomDynamicEmbedder:
    def __init__(self) -> None:
        self._dim: int | None = None

    @property
    def dimensions(self) -> int | None:
        return self._dim

    async def embed_query(self, text: str) -> list[float]:
        vec = [float(len(text)), 1.0]
        self._dim = len(vec)
        return vec

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = [[float(len(t)), 0.0] for t in texts]
        self._dim = len(vecs[0])
        return vecs


@pytest.mark.asyncio
async def test_custom_embedder_extensibility_without_inheritance() -> None:
    embedder: Embedder = _CustomDynamicEmbedder()
    assert isinstance(embedder, Embedder)
    assert embedder.dimensions is None

    q_vec = await embedder.embed_query("hi")
    assert q_vec == [2.0, 1.0]
    assert embedder.dimensions == 2

    d_vecs = await embedder.embed_documents(["hello", "world!"])
    assert d_vecs == [[5.0, 0.0], [6.0, 0.0]]
    assert await embedder.embed_documents([]) == []
