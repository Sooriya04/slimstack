# `slimstack.types`

Frozen Pydantic v2 data contracts shared across SlimStack.

## Public API
- **Documents:** `Document` (UUIDv4 default `id`, `content`, `metadata`) and `Chunk` (`id`, `doc_id`, `content`, `metadata`, optional `embedding`).
- **Messages:** `Role` (`"system" | "user" | "assistant" | "tool"`), `ToolCall` (`id`, `name`, `arguments`), and `Message` (`role`, `content`, `tool_calls`, `tool_call_id`).
- **Engine:** `Usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`), `ModelResponse` (`message`, `usage`), and `StreamChunk` (`delta`, `tool_calls`, `finish_reason`, `usage`).
