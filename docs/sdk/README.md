# SlimStack SDK Documentation

`slimstack` is a lightweight, zero-bloat Python orchestration library for LLMs and agent systems.

## Modules

- [Message & Tool Contracts (`slimstack.types`)](messages.md) — Immutable, provider-agnostic `Role`, `ToolCall`, and `Message` contracts.
- [Document & Chunk Contracts (`slimstack.types`)](documents.md) — Pure data representations `Document` and `Chunk` for RAG pipelines.
- [Engine I/O Contracts (`slimstack.types`)](engine.md) — Provider-independent execution models `Usage`, `ModelResponse`, and `StreamChunk`.
- [Model Engine (`slimstack.models`)](models.md) — Unified async client for OpenAI-compatible chat completions and streaming.
- [Tool Reflection & Execution (`slimstack.tools`)](tools.md) — Lightweight `@tool` decorator, `ToolRegistry`, and argument-validated tool execution.
- [Agent Execution Loop (`slimstack.agents`)](agents.md) — Autonomous agent loop connecting models and tools.
- [Document Loaders (`slimstack.loaders`)](loaders.md) — Minimal text and document loaders producing `Document` objects.
