"""Model-backed conversation summary memory for SlimStack."""

from __future__ import annotations

from slimstack.models import Model
from slimstack.types.messages import Message

_SYSTEM_PROMPT = (
    "Progressively summarize the conversation, incorporating the new message "
    "into the existing summary while preserving key facts and context. "
    "Return only the updated summary."
)


class ConversationSummaryMemory:
    """Async-first memory that maintains a running summary via a SlimStack Model."""

    def __init__(self, model: Model, *, summary: str = "") -> None:
        if not isinstance(model, Model):
            raise TypeError(f"model must be a Model, got {type(model).__name__}.")
        if not isinstance(summary, str):
            raise TypeError(f"summary must be a str, got {type(summary).__name__}.")
        self._model = model
        self._summary = summary

    async def add(self, message: Message) -> None:
        """Incorporate a new Message into the running conversation summary."""
        if not isinstance(message, Message):
            raise TypeError(f"message must be a Message, got {type(message).__name__}.")

        new_line = f"{message.role}: {message.content or ''}"
        if self._summary:
            user_prompt = f"Current summary:\n{self._summary}\n\nNew message:\n{new_line}"
        else:
            user_prompt = f"New message:\n{new_line}"

        response = await self._model.agenerate(
            [
                Message(role="system", content=_SYSTEM_PROMPT),
                Message(role="user", content=user_prompt),
            ]
        )
        self._summary = (response.message.content or "").strip()

    async def get_summary(self) -> str:
        """Return the current conversation summary."""
        return self._summary

    async def clear(self) -> None:
        """Reset the stored conversation summary."""
        self._summary = ""
