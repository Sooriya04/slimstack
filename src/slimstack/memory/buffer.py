"""Minimal in-memory conversation buffer for SlimStack."""

from __future__ import annotations

from slimstack.types.messages import Message


class ConversationBufferMemory:
    """Async-first in-memory buffer storing full conversation history in order."""

    def __init__(self) -> None:
        self._messages: list[Message] = []

    async def add(self, message: Message) -> None:
        """Append a Message to the conversation history."""
        if not isinstance(message, Message):
            raise TypeError(f"message must be a Message, got {type(message).__name__}.")
        self._messages.append(message)

    async def get_messages(self) -> list[Message]:
        """Return a shallow copy of the stored conversation history."""
        return list(self._messages)

    async def clear(self) -> None:
        """Remove all messages from the conversation history."""
        self._messages.clear()
