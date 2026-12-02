# AGENTS.md — slimstack Engineering Guide

## Mission
`slimstack` is a standalone, zero-bloat Python library replacing LangChain's core orchestration primitives. Keep the codebase small, explicit, strictly typed, and free of framework magic.

## Hard Constraints
1. **Dependencies (Core Release):** Only `httpx>=0.28.1` and `pydantic>=2.14.0` on Python `>=3.11` (note: `0.0.1` is an empty placeholder release with zero dependencies). Never add `langchain*`, database drivers, telemetry servers, or cloud vendor SDKs to the core package.
2. **Flat Public API:** Export all public primitives directly from `slimstack` (`__init__.py`):
   `Runnable`, `Sequence`, `Parallel`, `Lambda`, `Prompt`, `ChatModel`, `StrParser`, `JsonParser`, `Tool`, `tool`, `TraceContext`, `RunEvent`.
   Do not bury primitives in deep nested subpackages.
3. **Code Budget & Style:** Keep the entire `src/slimstack/` implementation compact (~400–600 LOC total across modules), strictly type-annotated with `py.typed`, and free of metaclass hacks.
4. **Zero Network I/O in Telemetry:** `callbacks.py` emits in-memory `RunEvent` objects via `contextvars` to registered local callbacks only. External trace shippers plug in via `register_callback(fn)` outside core.

## Module Layout
- `_http.py` — Shared `_AsyncHTTPClientMixin` (`aclose`, `__aenter__`/`__aexit__`, `_get_headers`, `_sanitize`).
- `models.py` — `Model` and `ModelError` for OpenAI-compatible `/v1/chat/completions` (sync/async + SSE streaming).
- `agents.py` — `Agent`, `AgentResult`, and `run_agent` orchestration loop.
- `embeddings/` — `Embedder` protocol, `EmbeddingError`, and `OpenAIEmbeddings` (`/v1/embeddings`).
- `loaders/` — `TextLoader`, `MarkdownLoader`, `PDFLoader` producing `Document` instances.
- `chunkers/` — `Chunker` protocol, `RecursiveTextChunker`, and `MarkdownChunker`.
- `tools/` — `@tool` decorator, `Tool`, `ToolRegistry`, `ToolResult`, `ToolError`.
- `types/` — Frozen Pydantic contracts (`Document`, `Chunk`, `Message`, `Role`, `ToolCall`, `Usage`, `ModelResponse`, `StreamChunk`).

## Testing Rules
- All unit tests live in `tests/` (`test_core.py`, `test_prompts_parsers.py`, `test_models.py`, `test_tools_callbacks.py`).
- Use `httpx.MockTransport` for all HTTP/SSE tests—the test suite must pass offline with no live LLM server.
- Run `pytest` and verify every test passes before finishing any change.
