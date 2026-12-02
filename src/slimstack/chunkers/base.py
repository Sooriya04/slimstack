"""Chunker protocol contract for SlimStack."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from slimstack.types.documents import Chunk, Document


@runtime_checkable
class Chunker(Protocol):
    """Protocol for document chunkers."""

    def chunk(self, documents: Iterable[Document]) -> list[Chunk]:
        """Split an iterable of Documents into Chunk objects."""
        ...
