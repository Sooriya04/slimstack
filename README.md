# slimstack

**The unbloated AI stack.** Minimal, zero-bloat inference and agent orchestration primitives for Python.

> **Status:** `0.0.1` — Initial package reservation. Core orchestration primitives are under active development.

## Why slimstack?

Most LLM frameworks bury simple composition under deep class hierarchies, heavy transitive dependencies, and opaque abstractions. `slimstack` is designed to give you the useful primitives—composable runnables, prompts, OpenAI-compatible model clients, structured parsers, schema-typed tools, and local trace hooks—in a few hundred lines of readable, strictly typed Python.

## Planned Design

- **Minimal footprint:** Only `httpx`, `pydantic`, and `uuid6` in core (with `pypdf`, `chromadb`, `faiss-cpu`, and `qdrant-client` as optional extras — no `langchain*` packages, no vendor SDK bloat, no mandatory telemetry servers).
- **Flat public API:** Everything imported straight from `slimstack` (`Agent`, `Model`, `Tool`, `tool`, `TextLoader`, `MarkdownLoader`, `PDFLoader`, etc.).
- **Sync, async, and streaming:** First-class async model inference, streaming deltas, and autonomous multi-turn tool loops.
- **OpenAI-compatible by default:** Works out of the box with local servers (Ollama, `llama.cpp`, vLLM) and hosted OpenAI-compatible endpoints.
- **Document Loaders:** Built-in zero-bloat loaders (`TextLoader`, `MarkdownLoader`, `PDFLoader`) supporting lazy generators and file safety limits.

## Installation

```bash
pip install slimstack
```

## Quick Example: Document Loaders

```python
from slimstack import MarkdownLoader, PDFLoader, TextLoader

# Verbatim text & markdown loading
docs = TextLoader().load("notes.txt")
md_docs = MarkdownLoader().load("README.md")

# Page-by-page streaming PDF loading
pdf_loader = PDFLoader()
for page_doc in pdf_loader.lazy_load("report.pdf"):
    print(f"Page {page_doc.metadata['page_number']}: {len(page_doc.content)} chars")
```

## Embeddings

SlimStack provides a provider-independent async embedding interface (`Embedder` Protocol) with no coupling to loaders, chunkers, or vector stores:

- **Contracts:** `Embedder` (`@runtime_checkable` `Protocol` with dynamic `dimensions` discovery, `embed_query`, and `embed_documents`) and `EmbeddingError`.
- **Backend:** `OpenAIEmbeddings` — async OpenAI-compatible `/v1/embeddings` client built on `httpx.AsyncClient` with batching and secret redaction.

## Vector Stores

SlimStack provides a minimal, async-first vector storage and similarity search interface (`VectorStore` Protocol) decoupled from embedding generation, document loaders, and chunkers:

- **Contracts:** `VectorRecord` (frozen Pydantic v2 model with `id`, `vector`, optional `text`, and `metadata`; defaults `id` to an RFC 9562 UUIDv7 string via `uuid6`) and `SearchResult` (`record`, finite `score`).
- **Backend:** `InMemoryVectorStore(dimensions=None, metric="cosine")` — pure-Python reference store supporting `"cosine"` (default), `"dot"`, and `"euclidean"` (negative distance, higher is more similar).
- **Validation & Filtering:** Enforces non-empty finite float vectors, locks `dimensions` on first insert if unset (rejecting mismatches atomically), and supports exact-match `metadata` filtering on `search(..., k=5, filter=...)`.
- **Limitations:** `InMemoryVectorStore` performs $O(N \cdot D)$ linear scans with exact-match metadata filtering only; external vector database adapters are not included.

## Retrieval

SlimStack provides a minimal async `Retrieval` class composing `Embedder` and `VectorStore` without coupling to loaders, chunkers, or provider SDKs:

- **Ingestion (`await retrieval.ingest(items)`):** Accepts `Document` and/or `Chunk` sequences, reuses precomputed `Chunk.embedding` values, batch-embeds remaining items in a single `embed_documents` call, and stores `VectorRecord`s via `VectorStore.add`.
- **Search (`await retrieval.search(query, *, k=5, filter=None, score_threshold=None)`):** Embeds `query` via `embed_query`, queries `VectorStore.search`, optionally filters by `score >= score_threshold`, and returns frozen `RetrievedChunk` (`id`, `content`, `score`, `metadata`) objects.

```python
from slimstack import Document, InMemoryVectorStore, OpenAIEmbeddings, Retrieval

embedder = OpenAIEmbeddings(api_key="...", model="text-embedding-3-small")
store = InMemoryVectorStore(metric="cosine")
retrieval = Retrieval(embedder, store)

await retrieval.ingest([Document(content="SlimStack is minimal.", metadata={"topic": "intro"})])
hits = await retrieval.search("minimal", k=3, filter={"topic": "intro"}, score_threshold=0.5)
```

## Conversation Memory

SlimStack provides five minimal, async-first in-memory conversation components using `Message`:

- **`ConversationBufferMemory`**: Retains the complete conversation history in insertion order (`add(message)`, `get_messages()`, `clear()`).
- **`ConversationBufferWindowMemory(k)`**: Retains only the most recent `k` messages, automatically evicting the oldest (`add(message)`, `get()`, `clear()`).
- **`ConversationSummaryMemory(model, *, summary="")`**: Uses a `Model` via `agenerate()` to maintain a progressively updated conversation summary (`add(message)`, `get_summary()`, `clear()`).
- **`ConversationSummaryBufferMemory(model, max_token_limit=2000, *, summary="")`**: Keeps recent messages within `max_token_limit` and summarizes older evicted messages (`add(message)`, `get_messages()`, `get_summary()`, `clear()`).
- **`ConversationTokenBufferMemory(max_token_limit=2000, *, token_counter=None)`**: Retains recent messages within `max_token_limit` without summarization (`add(message)`, `get()`, `clear()`).

Both return shallow copies so caller mutations cannot alter internal state.

```python
from slimstack import ConversationBufferMemory, ConversationBufferWindowMemory, Message

buf = ConversationBufferMemory()
await buf.add(Message(role="user", content="Hello"))
history = await buf.get_messages()

win = ConversationBufferWindowMemory(k=10)
await win.add(Message(role="user", content="Latest turn"))
recent = await win.get()
```

They can be passed into `Agent` workflows manually by reading `await buf.get_messages()` (or `await win.get()`) as the message history.

## Checkpoints & Recovery

SlimStack supports execution checkpointing, process-restart resume, HITL persistence, and lifecycle management via `InMemoryCheckpointStore`, `JSONLCheckpointStore`, and `SQLiteCheckpointStore`. See [Checkpoints & Recovery](docs/sdk/checkpoints.md) and the [SDK Documentation](docs/sdk/README.md).

## License

MIT — see [LICENSE](LICENSE).
