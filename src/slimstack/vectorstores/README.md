# `slimstack.vectorstores`

Provider-independent async vector storage and similarity search.

```python
from slimstack import InMemoryVectorStore, SearchResult, VectorRecord, VectorStore, VectorStoreError
# Optional backends (lazy-loaded):
from slimstack.vectorstores import ChromaVectorStore, FAISSVectorStore, QdrantVectorStore
```

---

## Core Contracts (`vectorstores/base.py`)

- **`VectorStore`**: `@runtime_checkable` async `Protocol`:
  - `dimensions -> int | None`
  - `async add(records: Sequence[VectorRecord]) -> list[str]` (upsert semantics)
  - `async get(ids: Sequence[str]) -> list[VectorRecord | None]` (order-preserving)
  - `async delete(ids: Sequence[str] | None = None, *, filter: Mapping[str, Any] | None = None) -> int` (idempotent deletion by ID and/or metadata filter, returns deleted count)
  - `async search(query_vector, *, k=5, filter=None) -> list[SearchResult]`
- **`VectorRecord`**: Frozen Pydantic v2 model (`id` defaults to RFC 9562 UUIDv7 via `uuid6`, finite non-empty `vector`, optional `text`, shallow-copied `metadata`).
- **`SearchResult`**: Frozen Pydantic v2 model (`record`, finite `score`; higher is always more similar).
- **`VectorStoreError`**: Raised on backend/operational failures (`ValueError` is raised for caller contract violations).

---

## Backends

- **`InMemoryVectorStore(dimensions=None, metric="cosine")`**: Pure-Python linear scan (`"cosine"`, `"dot"`, `"euclidean"`).
- **`ChromaVectorStore(collection_name="slimstack", *, path=None, client=None, dimensions=None, metric="cosine")`** (`slimstack[chroma]`): Disables Chroma's default embedder; stores `float32` vectors.
- **`FAISSVectorStore(dimensions, metric="cosine")`** (`slimstack[faiss]`): `IndexIDMap2` over `IndexFlatIP`/`IndexFlatL2`, cancellation-safe `threading.Lock`, and atomic `save(path)` / `load(path)`.
- **`QdrantVectorStore(collection_name="slimstack", *, path=None, url=None, api_key=None, location=None, client=None, dimensions=None, metric="cosine")`** (`slimstack[qdrant]`): Native `AsyncQdrantClient`, `query_points()`, deterministic UUIDv5 mapping for non-UUID string IDs, and `aclose()` / `async with` lifecycle.
