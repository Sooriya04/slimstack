"""Hybrid buffer + summary conversation memory for SlimStack."""

from __future__ import annotations

from slimstack.models import Model
from slimstack.types.messages import Message

_SYSTEM_PROMPT = (
    "Progressively summarize the conversation, incorporating the new lines "
    "into the existing summary while preserving key facts and context. "
    "Return only the updated summary."
)


def _estimate_tokens(message: Message) -> int:
    text = f"{message.role}: {message.content or ''}"
    return max(1, (len(text) + 3) // 4)


class ConversationSummaryBufferMemory:
    """Keeps recent messages in a token-bounded buffer and summarizes older ones."""

    def __init__(
        self,
        model: Model,
        max_token_limit: int = 2000,
        *,
        summary: str = "",
    ) -> None:
        if not isinstance(model, Model):
            raise TypeError(f"model must be a Model, got {type(model).__name__}.")
        if (
            isinstance(max_token_limit, bool)
            or not isinstance(max_token_limit, int)
            or max_token_limit <= 0
        ):
            raise ValueError("max_token_limit must be a positive integer.")
        if not isinstance(summary, str):
            raise TypeError(f"summary must be a str, got {type(summary).__name__}.")

        self._model = model
        self._max_token_limit = max_token_limit
        self._summary = summary
        self._messages: list[Message] = []

    @property
    def max_token_limit(self) -> int:
        """Configured token threshold for the recent message buffer."""
        return self._max_token_limit

    async def add(self, message: Message) -> None:
        """Append a message, summarizing oldest messages if the token limit is exceeded."""
        if not isinstance(message, Message):
            raise TypeError(f"message must be a Message, got {type(message).__name__}.")

        candidate = [*self._messages, message]
        total_tokens = sum(_estimate_tokens(m) for m in candidate)
        evicted: list[Message] = []

        while candidate and total_tokens > self._max_token_limit:
            oldest = candidate.pop(0)
            evicted.append(oldest)
            total_tokens -= _estimate_tokens(oldest)

        new_summary = self._summary
        if evicted:
            lines = "\n".join(f"{m.role}: {m.content or ''}" for m in evicted)
            if self._summary:
                user_prompt = f"Current summary:\n{self._summary}\n\nNew lines:\n{lines}"
            else:
                user_prompt = f"New lines:\n{lines}"

            response = await self._model.agenerate(
                [
                    Message(role="system", content=_SYSTEM_PROMPT),
                    Message(role="user", content=user_prompt),
                ]
            )
            new_summary = (response.message.content or "").strip()

        self._summary = new_summary
        self._messages = candidate

    async def get_summary(self) -> str:
        """Return the current summary of evicted messages."""
        return self._summary

    async def get_messages(self) -> list[Message]:
        """Return the summary (as a system message, if non-empty) plus buffered recent messages."""
        if self._summary:
            return [
                Message(
                    role="system",
                    content=f"Summary of earlier conversation:\n{self._summary}",
                ),
                *self._messages,
            ]
        return list(self._messages)

    async def clear(self) -> None:
        """Clear both buffered messages and the stored summary."""
        self._messages.clear()
        self._summary = ""
