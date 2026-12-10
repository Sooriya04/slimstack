"""Lightweight, dependency-free token estimation and context budget helpers.

All token counts produced by the built-in heuristic are deterministic estimates
for local budget accounting, not provider-authoritative tokenizer counts.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from slimstack.types.messages import Message

TokenCounter = Callable[[Message], int]

_MESSAGE_OVERHEAD_TOKENS = 4
_TOOL_CALL_OVERHEAD_TOKENS = 3
_TOOL_SCHEMA_OVERHEAD_TOKENS = 4


class ContextBudgetExceededError(ValueError):
    """Raised when estimated input tokens exceed the configured input budget."""

    def __init__(
        self,
        estimated_tokens: int,
        available_tokens: int,
        max_context_tokens: int,
        reserve_output_tokens: int,
    ) -> None:
        self.estimated_tokens = estimated_tokens
        self.available_tokens = available_tokens
        self.max_context_tokens = max_context_tokens
        self.reserve_output_tokens = reserve_output_tokens
        super().__init__(
            f"Estimated input context ({estimated_tokens} tokens) exceeds available "
            f"input budget ({available_tokens} tokens; "
            f"max_context_tokens={max_context_tokens}, "
            f"reserve_output_tokens={reserve_output_tokens})."
        )


def validate_token_count(count: Any) -> int:
    """Validate that a token counter returned a non-negative integer (not bool)."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(
            f"token_counter must return a non-negative integer, got {count!r}."
        )
    return count


def _safe_json_dumps(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        return str(value)


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    byte_len = len(text.encode("utf-8"))
    return (byte_len + 3) // 4


def estimate_message_tokens(
    message: Message,
    *,
    token_counter: TokenCounter | None = None,
) -> int:
    """Estimate token count for a single Message.

    Uses ``token_counter`` when provided (validating non-negative ``int`` output);
    otherwise applies a deterministic heuristic covering role, content, framing
    overhead, ``tool_call_id``, and any ``tool_calls`` with serialized arguments.
    """
    if token_counter is not None:
        return validate_token_count(token_counter(message))

    parts: list[str] = [message.role]
    if message.content:
        parts.append(message.content)
    if message.tool_call_id is not None:
        parts.append(message.tool_call_id)

    tokens = _MESSAGE_OVERHEAD_TOKENS + _estimate_text_tokens(" ".join(parts))

    if message.tool_calls:
        for tc in message.tool_calls:
            tc_text = f"{tc.id} {tc.name} {_safe_json_dumps(tc.arguments)}"
            tokens += _TOOL_CALL_OVERHEAD_TOKENS + _estimate_text_tokens(tc_text)

    return tokens


def estimate_tool_schemas_tokens(
    tools: Sequence[Mapping[str, Any]] | None,
) -> int:
    """Estimate token count for OpenAI-compatible tool schema definitions."""
    if not tools:
        return 0
    return (
        len(tools) * _TOOL_SCHEMA_OVERHEAD_TOKENS
        + _estimate_text_tokens(_safe_json_dumps(list(tools)))
    )


def estimate_context_tokens(
    messages: Sequence[Message],
    tools: Sequence[Mapping[str, Any]] | None = None,
    *,
    token_counter: TokenCounter | None = None,
) -> int:
    """Estimate total input context tokens for a message history and tool schemas."""
    msg_tokens = sum(
        estimate_message_tokens(msg, token_counter=token_counter)
        for msg in messages
    )
    return msg_tokens + estimate_tool_schemas_tokens(tools)
