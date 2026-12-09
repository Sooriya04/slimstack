# `slimstack.embeddings`

Provider-independent async embedding contracts and OpenAI-compatible client.

## Public API
- `Embedder`: `@runtime_checkable` async `Protocol` with `dimensions: int | None`, `embed_query(text: str) -> list[float]`, and `embed_documents(texts: Sequence[str]) -> list[list[float]]`.
- `EmbeddingError`: Exception raised on transport, HTTP, or output vector validation failures (carries optional `status_code`).
- `OpenAIEmbeddings`: Async `/v1/embeddings` client built on `httpx.AsyncClient` with batching, dynamic dimension discovery, and secret redaction.

## Example
```python
from slimstack import OpenAIEmbeddings

async with OpenAIEmbeddings(api_key="...", model="text-embedding-3-small") as emb:
    vec = await emb.embed_query("hello world")
```
