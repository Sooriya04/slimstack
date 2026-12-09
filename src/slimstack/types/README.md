# `slimstack.types`

Frozen Pydantic v2 data contracts (`ConfigDict(frozen=True)`) shared across SlimStack.

```python
from slimstack.types import (
    Chunk,
    Document,
    Message,
    ModelResponse,
    Role,
    StreamChunk,
    ToolCall,
    Usage,
)
# Document and Chunk are also exported at root:
from slimstack import Chunk, Document
```

---

## Documents (`types/documents.py`)

- **`Document`**: `id: str` (default UUIDv4 string), `content: str`, `metadata: dict[str, Any] = {}`.
- **`Chunk`**: `id: str`, `doc_id: str`, `content: str`, `metadata: dict[str, Any] = {}` (shallow-copied on init), `embedding: list[float] | None = None`.

---

## Messages (`types/messages.py`)

- **`Role`**: `Literal["system", "user", "assistant", "tool"]`.
- **`ToolCall`**: `id: str`, `name: str`, `arguments: dict[str, Any]`.
- **`Message`**: `role: Role`, `content: str | None = None`, `tool_calls: tuple[ToolCall, ...] | None = None`, `tool_call_id: str | None = None`.

---

## Engine I/O (`types/engine.py`)

- **`Usage`**: `prompt_tokens: int >= 0`, `completion_tokens: int >= 0`, `total_tokens: int >= 0`.
- **`ModelResponse`**: `message: Message`, `usage: Usage | None = None`.
- **`StreamChunk`**: `delta: str`, `finish_reason: str | None = None`, `usage: Usage | None = None`.
