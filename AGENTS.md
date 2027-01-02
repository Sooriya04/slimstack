# AGENTS.md — slimstack Engineering Guide

## Mission
`slimstack` is a standalone, minimal, async-first Python library replacing LangChain's core orchestration primitives. Keep the codebase explicit, strictly typed, and free of framework magic.

## Hard Constraints
1. **Dependencies (Core Release):** Only `httpx>=0.28.1`, `pydantic>=2.14.0`, and `uuid6>=2025.0.1` on Python `>=3.10` (optional extras: `pdf`, `chroma`, `faiss`, `qdrant`). Never add `langchain*`, database drivers, telemetry servers, or cloud vendor SDKs to the core package.
2. **Flat Lazy Public API:** Export all public primitives directly from `slimstack` (`__init__.py` via PEP 562 `__getattr__` + `TYPE_CHECKING` + `_EXPORTS`). Do not bury core primitives behind deep import paths.
3. **Strict Typing & Style:** Maintain strict type annotations with `py.typed`, frozen Pydantic v2 contracts, and no metaclass hacks.
4. **Zero Network I/O in Telemetry:** `events.py` dispatches typed in-memory `LifecycleEvent` objects via `contextvars` to local `CallbackHandler` / callable observers only. External trace shippers plug in via `callbacks=[...]` outside core.
5. **Documentation Sync:** Keep `README.md`, `CHANGELOG.md`, `docs/sdk/`, and this guide synchronized whenever public APIs, defaults, or packaging change.

## Module Layout
- `_http.py` — Shared `_AsyncHTTPClientMixin` (`aclose`, `__aenter__`/`__aexit__`, `_get_headers`, `_sanitize`, `_validate_timeout`).
- `_retry.py` — Exponential backoff, jitter, and `Retry-After` helpers.
- `models.py` — `Model`, `RetryPolicy`, `ModelError`, and `ModelTimeoutError` for OpenAI-compatible `/v1/chat/completions` (async `agenerate()` + SSE `astream()`).
- `agents.py` & `_agent_resume.py` — `Agent`, `AgentResult`, `run_agent`, `run()`/`astream()`, timeouts, budgets, HITL & checkpoint resume mixin.
- `multi_agent.py` — `RunnableAgent`, `Agent.as_tool()`, `DelegationPolicy`, `DelegationResult`, `DelegationError`, `run_parallel_agents()`, `run_sequential_agents()`.
- `checkpoints.py` — `AgentState`, `InterruptedRunState`, `CheckpointStore`, `InMemoryCheckpointStore`, `JSONLCheckpointStore`, `SQLiteCheckpointStore`, retention & recovery inspection.
- `hitl.py` — `ApprovalPolicy`, `ApprovalRequest`, `ApprovalResponse`, `PendingExecution`, schema hash verification.
- `parsers/` — `OutputConfig`, `OutputParser`, `PydanticParser`, `JsonParser`, `MarkdownParser`, `XmlParser`, `CsvParser`, `ListParser`, primitive parsers, `StrParser`.
- `events.py` — `LifecycleEvent` union, `CallbackHandler`, `CallbackLike`, `contextvars` dispatch.
- `context.py` & `tokens.py` — Token estimation, `reduce_context()`, shared-memory locking, turn persistence with rollback.
- `memory/` — `ConversationBuffer*`, `ConversationSummary*`, `ConversationTokenBufferMemory`, `LongTermMemory`, `EntityMemory`, `KnowledgeGraphMemory`.
- `embeddings/` — `Embedder` protocol, `EmbeddingError`, `OpenAIEmbeddings` (`/v1/embeddings`).
- `vectorstores/` — `VectorStore` protocol, `InMemoryVectorStore`, optional `ChromaVectorStore`, `FAISSVectorStore`, `QdrantVectorStore`.
- `retrieval.py` — `Retrieval` and `RetrievedChunk`.
- `loaders/` — `TextLoader`, `MarkdownLoader`, `PDFLoader` (`slimstack[pdf]`).
- `chunkers/` — `Chunker` protocol, `RecursiveTextChunker`, `MarkdownChunker`.
- `tools/` — `@tool` decorator, `Tool`, `ToolRegistry`, `ToolResult`, `ToolError`.
- `types/` — Frozen Pydantic contracts (`Document`, `Chunk`, `Message`, `Role`, `ToolCall`, `ToolCallDelta`, `Usage`, `ModelResponse`, `StreamChunk`).

## Testing Rules
- All unit and integration tests live in `tests/` and must pass offline (`httpx.MockTransport` — no live LLM server required).
- Run `.venv/bin/pytest` (and `uvx ruff check src/slimstack --select E9,F63,F7,F82`) before finishing any change.
