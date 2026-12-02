"""Provider-independent vector store contracts and in-memory backend."""

from slimstack.vectorstores.base import (
    SearchResult,
    VectorRecord,
    VectorStore,
    VectorStoreError,
)
from slimstack.vectorstores.memory import InMemoryVectorStore

__all__ = [
    "InMemoryVectorStore",
    "SearchResult",
    "VectorRecord",
    "VectorStore",
    "VectorStoreError",
]
