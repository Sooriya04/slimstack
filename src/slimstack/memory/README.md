# `slimstack.memory`

Async-first conversation memory primitives using `Message`.

## Public API
- `ConversationBufferMemory`: Retains the complete conversation history in insertion order (`add(message)`, `get_messages()`, `clear()`).
- `ConversationBufferWindowMemory(k)`: Retains only the most recent `k` messages using `deque(maxlen=k)`, evicting the oldest (`add(message)`, `get()`, `clear()`).
- `ConversationSummaryMemory(model, *, summary="")`: Uses a `Model` via `agenerate()` to maintain a progressively updated conversation summary (`add(message)`, `get_summary()`, `clear()`).

## Example
```python
from slimstack import ConversationBufferWindowMemory, Message

mem = ConversationBufferWindowMemory(k=10)
await mem.add(Message(role="user", content="Hello"))
recent = await mem.get()
```
