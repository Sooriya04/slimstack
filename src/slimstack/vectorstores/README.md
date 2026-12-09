# `slimstack.vectorstores`

Provider-independent async vector storage and similarity search.

## Public API
- `VectorStore`: `@runtime_checkable` async `Protocol` (`dimensions`, `add`, `get`, `delete`, `search`).
- `VectorRecord`: Frozen Pydantic v2 model with RFC 9562 UUIDv7 default `id` (`uuid6`), finite float `vector`, optional `text`, and shallow-copied `metadata`.
- `SearchResult`: Frozen Pydantic v2 model (`record`, finite `score`; higher is more similar).
- `VectorStoreError`: Exception for backend/operational failures.
- `InMemoryVectorStore(dimensions=None, metric="cosine")`: Pure-Python reference store (`"cosine"`, `"dot"`, `"euclidean"`).
- **Optional Backends (lazy-loaded):** `ChromaVectorStore` (`slimstack[chroma]`), `FAISSVectorStore` (`slimstack[faiss]`), `QdrantVectorStore` (`slimstack[qdrant]`).
