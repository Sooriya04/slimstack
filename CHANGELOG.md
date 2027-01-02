# Changelog

All notable changes to `slimstack` are documented in this file.

## [0.1.0] - 2026-12-14

Initial feature-complete release of SlimStack's core single-agent, RAG, checkpointing, and multi-agent primitives.

### Added
- **Model & Streaming Engine (`Model`, `RetryPolicy`, `ModelResponse`, `StreamChunk`):**
  - Async OpenAI-compatible `/v1/chat/completions` client (`agenerate()`, `astream()`) with SSE streaming, `ToolCallDelta` reconstruction, request timeouts (`ModelTimeoutError`), and configurable exponential-backoff retries with jitter and `Retry-After` support.
- **Tools & Parallel Execution (`@tool`, `Tool`, `ToolRegistry`, `ToolResult`):**
  - Automatic Pydantic schema reflection from Python type hints and docstrings, sync-to-thread offloading (`asyncio.to_thread()`), bounded parallel execution (`max_tool_concurrency`), and error isolation.
- **Autonomous Agent & Reliability (`Agent`, `AgentResult`, `run_agent`):**
  - `Agent.run()` and `Agent.astream()` with `max_iterations`, `max_tool_executions`, `run_timeout`, `model_timeout`, `tool_timeout`, `deadline`, and token-budget context reduction (`reduce_context`, `estimate_context_tokens`).
- **Structured Output (`OutputConfig`, `slimstack.parsers`):**
  - `PydanticParser`, `JsonParser`, `MarkdownParser`, `XmlParser`, `CsvParser`, `ListParser`, `BooleanParser`, `NumberParser`, `EnumParser`, `StrParser`, and bounded output-correction retries (`OutputCorrectionEvent`).
- **Human-in-the-Loop (`ApprovalPolicy`, `ApprovalRequest`, `ApprovalResponse`, `PendingExecution`):**
  - Pause/resume workflows (`Agent.resume()`, `Agent.astream_resume()`, `Agent.resume_from_checkpoint()`, `Agent.astream_resume_from_checkpoint()`) supporting `approve`, `reject`, `edit`, and `cancel` decisions with tool schema hash verification.
- **State, Checkpointing & Lifecycle (`AgentState`, `InterruptedRunState`, `CheckpointStore`):**
  - Backends: `InMemoryCheckpointStore`, `JSONLCheckpointStore` (with `compact()`), and `SQLiteCheckpointStore` (WAL + `BEGIN IMMEDIATE` transactions).
  - Resumption & lifecycle: `Agent.resume_run()`, `Agent.astream_resume_run()`, `load_checkpoint()`, `inspect_run_recovery()`, `list_states()`, `list_checkpoints()`, `list_abandoned_runs()`, `delete_run()`, `delete_hitl_checkpoint()`, `cleanup()`, `RetentionPolicy`, `CleanupResult`, and `RunRecoveryInfo`.
- **Memory & RAG Primitives:**
  - Memory: `ConversationBufferMemory`, `ConversationBufferWindowMemory`, `ConversationSummaryMemory`, `ConversationSummaryBufferMemory`, `ConversationTokenBufferMemory`, `LongTermMemory`, `EntityMemory`, and `KnowledgeGraphMemory`, with per-memory concurrency locking.
  - Loaders & Chunkers: `TextLoader`, `MarkdownLoader`, `PDFLoader` (optional `pdf` extra), `RecursiveTextChunker`, and `MarkdownChunker`.
  - Embeddings & Vector Stores: `OpenAIEmbeddings`, `InMemoryVectorStore` (with ID and metadata-filter `delete()`), `Retrieval`, and optional `ChromaVectorStore`, `FAISSVectorStore`, and `QdrantVectorStore` extras.
- **Multi-Agent Composition & Safety (`RunnableAgent`, `DelegationPolicy`, `DelegationResult`, `DelegationError`):**
  - `Agent.as_tool()`, `run_parallel_agents()`, `run_sequential_agents()`, explicit `context` passing, depth/cycle/task-budget enforcement, and deadline propagation.
- **Observability:**
  - Typed `LifecycleEvent` contracts and `CallbackHandler` dispatch via `contextvars` with zero network I/O in core.

### Known Limitations
- Arbitrary external tools have **at-least-once** (not exactly-once) execution guarantees across crashes between tool side-effect completion and checkpoint persistence.
- `JSONLCheckpointStore` provides single-process async locking only (no cross-process locking).
- Parent-to-child callback inheritance propagates active `_callback_handlers` into nested `Agent` runs; HITL pauses inside delegated child agents raise `DelegationError` rather than bubbling nested `PendingExecution` objects to the parent.
