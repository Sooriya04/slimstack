"""Token-bounded conversation buffer memory for SlimStack."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

from slimstack.tokens import estimate_message_tokens, validate_token_count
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
        self._token_counter = token_counter or estimate_message_tokens
        self._messages: deque[Message] = deque()
        self._counts: deque[int] = deque()
        self._total_tokens: int = 0

    @property
    def max_token_limit(self) -> int:
        """Maximum retained token count."""
        return self._max_token_limit

    def _count_tokens(self, message: Message) -> int:
        return validate_token_count(self._token_counter(message))

    async def add(self, message: Message) -> None:
        """Append a Message and evict oldest messages until total tokens <= max_token_limit."""
        if not isinstance(message, Message):
            raise TypeError(f"message must be a Message, got {type(message).__name__}.")

        new_tokens = self._count_tokens(message)
        self._messages.append(message)
        self._counts.append(new_tokens)
        self._total_tokens += new_tokens

        while self._messages and self._total_tokens > self._max_token_limit:
            self._messages.popleft()
            self._total_tokens -= self._counts.popleft()

    async def get(self) -> list[Message]:
        """Return a shallow copy of retained messages in insertion order."""
        return list(self._messages)

    async def clear(self) -> None:
        """Remove all messages from the buffer."""
        self._messages.clear()
        self._counts.clear()
        self._total_tokens = 0
