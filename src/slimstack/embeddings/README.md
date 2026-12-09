# `slimstack.embeddings`

Provider-independent async embedding contracts and OpenAI-compatible `/v1/embeddings` client.

```python
from slimstack import Embedder, EmbeddingError, OpenAIEmbeddings
# or
from slimstack.embeddings import Embedder, EmbeddingError, OpenAIEmbeddings
```

---

## `Embedder` (Protocol)

`@runtime_checkable` structural async `Protocol`:

- `dimensions -> int | None`: Expected vector length, or `None` if unknown until the first call.
- `async embed_query(text: str) -> list[float]`: Embeds a single query string.
- `async embed_documents(texts: Sequence[str]) -> list[list[float]]`: Embeds a sequence of strings, preserving 1:1 input order.

---

## `EmbeddingError`

Exception raised on transport errors, HTTP non-2xx responses, malformed payloads, or invalid output vectors (empty, non-numeric/bool, `NaN`/`Inf`, or dimension mismatch). Carries `status_code: int | None = None`.

---

## `OpenAIEmbeddings`

```python
OpenAIEmbeddings(
    model: str,
    api_key: str | None = None,
    base_url: str = "https://api.openai.com/v1",
    dimensions: int | None = None,
    batch_size: int | None = None,
    timeout: float | httpx.Timeout | None = 30.0,
    client: httpx.AsyncClient | None = None,
)
```

- **API Key:** Uses `api_key` if provided, otherwise falls back to `os.environ.get("OPENAI_API_KEY")`. Redacts `api_key` in error messages.
- **Lifecycle:** Supports `async with OpenAIEmbeddings(...) as emb:` and `await emb.aclose()`. Caller-supplied `httpx.AsyncClient` instances are never closed by `aclose()`.
- **Validation:** Rejects non-string or empty/whitespace-only inputs with `ValueError`. Discovers `dimensions` dynamically on first response if `dimensions=None`.

## Example

```python
from slimstack import OpenAIEmbeddings

async with OpenAIEmbeddings(model="text-embedding-3-small", api_key="...") as emb:
    q_vec = await emb.embed_query("What is SlimStack?")
    d_vecs = await emb.embed_documents(["Doc 1", "Doc 2"])
```
