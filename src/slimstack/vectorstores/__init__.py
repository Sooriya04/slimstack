"""Provider-independent vector store contracts and backends."""

from typing import Any

from slimstack.vectorstores.base import (
    SearchResult,
    VectorRecord,
    VectorStore,
    VectorStoreError,
)
from slimstack.vectorstores.memory import InMemoryVectorStore

__all__ = [
    "ChromaVectorStore",
    "FAISSVectorStore",
    "InMemoryVectorStore",
    "QdrantVectorStore",
    "SearchResult",
    "VectorRecord",
    "VectorStore",
    "VectorStoreError",
]


def __getattr__(name: str) -> Any:
    if name == "ChromaVectorStore":
        from slimstack.vectorstores.chroma import ChromaVectorStore

        return ChromaVectorStore
    if name == "FAISSVectorStore":
        from slimstack.vectorstores.faiss import FAISSVectorStore

        return FAISSVectorStore
    if name == "QdrantVectorStore":
        from slimstack.vectorstores.qdrant import QdrantVectorStore

        return QdrantVectorStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
