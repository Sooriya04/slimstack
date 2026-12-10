"""Safe context reduction and message-window trimming for SlimStack."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from slimstack.tokens import (
    ContextBudgetExceededError,
    TokenCounter,
    estimate_context_tokens,
)
from slimstack.types.messages import Message


@dataclass(frozen=True)
class _MessageUnit:
    """An indivisible logical unit of conversation messages."""

    messages: tuple[Message, ...]
    pinned: bool = False


def _group_messages(messages: Sequence[Message]) -> list[_MessageUnit]:
    """Classify and group messages into atomic units with pinning metadata.

    - Leading system messages are pinned in order.
    - Assistant messages with ``tool_calls`` are grouped atomically with their
      matching ``role="tool"`` response messages.
    - Malformed or incomplete tool-call histories raise ``ValueError``.
    - The latest user message and all subsequent messages (current turn) are pinned.
    """
    n = len(messages)
    if n == 0:
        return []

    raw_units: list[tuple[tuple[Message, ...], bool]] = []
    idx = 0

    # Pin all contiguous leading system messages
    while idx < n and messages[idx].role == "system":
        raw_units.append(((messages[idx],), True))
        idx += 1

    while idx < n:
        msg = messages[idx]
        if msg.role == "tool":
            raise ValueError(
                f"Orphaned tool response message at index {idx} "
                f"(tool_call_id={msg.tool_call_id!r}) with no preceding assistant tool call."
            )

        if msg.role == "assistant" and msg.tool_calls:
            expected_ids = {tc.id for tc in msg.tool_calls}
            seen_ids: set[str] = set()
            group: list[Message] = [msg]
            idx += 1

            while idx < n and messages[idx].role == "tool":
                tool_msg = messages[idx]
                tc_id = tool_msg.tool_call_id
                if tc_id is None or tc_id not in expected_ids:
                    raise ValueError(
                        f"Tool response at index {idx} has unknown tool_call_id={tc_id!r}; "
                        f"expected one of {sorted(expected_ids)}."
                    )
                if tc_id in seen_ids:
                    raise ValueError(
                        f"Duplicate tool response for tool_call_id={tc_id!r} at index {idx}."
                    )
                seen_ids.add(tc_id)
                group.append(tool_msg)
                idx += 1

            missing = expected_ids - seen_ids
            if missing:
                raise ValueError(
                    f"Incomplete tool-call group: missing tool responses for {sorted(missing)}."
                )

            raw_units.append((tuple(group), False))
            continue

        raw_units.append(((msg,), False))
        idx += 1

    # Pin the latest user turn (latest user message and everything after it)
    latest_user_unit_idx: int | None = None
    for u_idx, (unit_msgs, is_pinned) in enumerate(raw_units):
        if not is_pinned and unit_msgs[0].role == "user":
            latest_user_unit_idx = u_idx

    units: list[_MessageUnit] = []
    for u_idx, (unit_msgs, is_pinned) in enumerate(raw_units):
        pinned = is_pinned or (
            latest_user_unit_idx is not None and u_idx >= latest_user_unit_idx
        )
        units.append(_MessageUnit(messages=unit_msgs, pinned=pinned))

    return units


def reduce_context(
    messages: Sequence[Message],
    *,
    max_context_tokens: int,
    reserve_output_tokens: int = 0,
    tools: Sequence[Mapping[str, Any]] | None = None,
    token_counter: TokenCounter | None = None,
) -> list[Message]:
    """Reduce conversation history to fit within the available input token budget.

    Preserves leading system messages, the current user turn, and atomic
    assistant/tool-call groups, evicting the oldest unpinned units first.
    Raises ``ContextBudgetExceededError`` if pinned context alone exceeds the budget.
    """
    if (
        isinstance(max_context_tokens, bool)
        or not isinstance(max_context_tokens, int)
        or max_context_tokens <= 0
    ):
        raise ValueError("max_context_tokens must be a positive integer.")
    if (
        isinstance(reserve_output_tokens, bool)
        or not isinstance(reserve_output_tokens, int)
        or reserve_output_tokens < 0
    ):
        raise ValueError("reserve_output_tokens must be a non-negative integer.")
    available = max_context_tokens - reserve_output_tokens
    if available <= 0:
        raise ValueError(
            "reserve_output_tokens must be less than max_context_tokens so "
            "available input budget is positive."
        )

    if not messages:
        return []

    units = _group_messages(messages)
    current_messages = [m for unit in units for m in unit.messages]
    estimated = estimate_context_tokens(
        current_messages,
        tools,
        token_counter=token_counter,
    )
    if estimated <= available:
        return current_messages

    while estimated > available:
        evict_idx = next((i for i, u in enumerate(units) if not u.pinned), None)
        if evict_idx is None:
            raise ContextBudgetExceededError(
                estimated_tokens=estimated,
                available_tokens=available,
                max_context_tokens=max_context_tokens,
                reserve_output_tokens=reserve_output_tokens,
            )
        units.pop(evict_idx)
        current_messages = [m for unit in units for m in unit.messages]
        estimated = estimate_context_tokens(
            current_messages,
            tools,
            token_counter=token_counter,
        )

    return current_messages
