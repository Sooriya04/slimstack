# `slimstack.memory`

Async-first conversation memory primitives built on `Message`.

```python
from slimstack import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryBufferMemory,
    ConversationSummaryMemory,
    ConversationTokenBufferMemory,
)
# or
from slimstack.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryBufferMemory,
    ConversationSummaryMemory,
    ConversationTokenBufferMemory,
)
```

---

## `ConversationBufferMemory`

Stores the complete `Message` history in insertion order.

- `async add(message: Message) -> None`
- `async get_messages() -> list[Message]` — returns a shallow copy (`list(self._messages)`).
- `async clear() -> None`

---

## `ConversationBufferWindowMemory(k: int)`

Retains only the most recent `k` messages using `collections.deque(maxlen=k)`, automatically evicting the oldest.

- `k` property returns configured window size.
- `async add(message: Message) -> None`
- `async get() -> list[Message]` — returns a shallow copy of retained messages.
- `async clear() -> None`
- **Validation:** Rejects `bool`, non-`int`, and `k <= 0` with `ValueError`.

---

## `ConversationSummaryMemory(model: Model, *, summary: str = "")`

Maintains a progressively updated conversation summary via `Model.agenerate()`.

- `async add(message: Message) -> None` — incorporates the new message into the running summary; leaves existing summary untouched if `ModelError` is raised.
- `async get_summary() -> str`
- `async clear() -> None`

All three implementations validate `isinstance(message, Message)` in `add()` and raise `TypeError` on invalid input.

---

## `ConversationSummaryBufferMemory(model: Model, max_token_limit: int = 2000, *, summary: str = "")`

Keeps recent messages within `max_token_limit` (using `_estimate_tokens`) and summarizes older evicted messages via `Model.agenerate()`.

- `async add(message: Message) -> None` — evicts and summarizes oldest messages atomically on overflow; leaves state unchanged if `ModelError` is raised.
- `async get_messages() -> list[Message]` — prepends the summary as a `system` `Message` when non-empty, followed by buffered messages.
- `async get_summary() -> str`
- `async clear() -> None`

---

## `ConversationTokenBufferMemory(max_token_limit: int = 2000, *, token_counter: Callable[[Message], int] | None = None)`

Retains recent messages within `max_token_limit`, evicting oldest messages without summarization.

- `async add(message: Message) -> None` — validates `token_counter` outputs (non-negative `int`, no `bool`) and leaves buffer unchanged on counter errors.
- `async get() -> list[Message]` — returns a shallow copy in insertion order.
- `async clear() -> None`

## Example

```python
from slimstack import ConversationBufferWindowMemory, Message

memory = ConversationBufferWindowMemory(k=10)
await memory.add(Message(role="user", content="Hello"))
recent = await memory.get()
```
