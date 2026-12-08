"""Sliding-window in-memory conversation buffer for SlimStack."""

from __future__ import annotations

from collections import deque

from slimstack.types.messages import Message


class ConversationBufferWindowMemory:
    """Async-first in-memory buffer retaining only the most recent k messages."""

    def __init__(self, k: int) -> None:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer.")
        self._k = k
        self._messages: deque[Message] = deque(maxlen=k)

    @property
    def k(self) -> int:
        """Maximum number of retained messages."""
        return self._k

    async def add(self, message: Message) -> None:
        """Append a Message, evicting the oldest if the window exceeds k."""
        if not isinstance(message, Message):
            raise TypeError(f"message must be a Message, got {type(message).__name__}.")
        self._messages.append(message)

    async def get(self) -> list[Message]:
        """Return a shallow copy of the retained messages in insertion order."""
        return list(self._messages)

    async def clear(self) -> None:
        """Remove all messages from the window."""
        self._messages.clear()
