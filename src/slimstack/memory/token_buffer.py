"""Token-bounded conversation buffer memory for SlimStack."""

from __future__ import annotations

from collections.abc import Callable

from slimstack.memory.summary_buffer import _estimate_tokens
from slimstack.types.messages import Message


class ConversationTokenBufferMemory:
    """Async-first buffer retaining recent messages within a token limit."""

    def __init__(
        self,
        max_token_limit: int = 2000,
        *,
        token_counter: Callable[[Message], int] | None = None,
    ) -> None:
        if (
            isinstance(max_token_limit, bool)
            or not isinstance(max_token_limit, int)
            or max_token_limit <= 0
        ):
            raise ValueError("max_token_limit must be a positive integer.")
        if token_counter is not None and not callable(token_counter):
            raise TypeError("token_counter must be callable or None.")

        self._max_token_limit = max_token_limit
        self._token_counter = token_counter or _estimate_tokens
        self._messages: list[Message] = []

    @property
    def max_token_limit(self) -> int:
        """Maximum retained token count."""
        return self._max_token_limit

    def _count_tokens(self, message: Message) -> int:
        count = self._token_counter(message)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(
                f"token_counter must return a non-negative integer, got {count!r}."
            )
        return count

    async def add(self, message: Message) -> None:
        """Append a Message and evict oldest messages until total tokens <= max_token_limit."""
        if not isinstance(message, Message):
            raise TypeError(f"message must be a Message, got {type(message).__name__}.")

        new_tokens = self._count_tokens(message)
        candidate = [*self._messages, message]
        counts = [self._count_tokens(m) for m in self._messages] + [new_tokens]
        total_tokens = sum(counts)

        while candidate and total_tokens > self._max_token_limit:
            candidate.pop(0)
            total_tokens -= counts.pop(0)

        self._messages = candidate

    async def get(self) -> list[Message]:
        """Return a shallow copy of retained messages in insertion order."""
        return list(self._messages)

    async def clear(self) -> None:
        """Remove all messages from the buffer."""
        self._messages.clear()
