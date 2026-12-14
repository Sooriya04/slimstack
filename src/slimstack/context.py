"""Safe context reduction and message-window trimming for SlimStack."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from weakref import WeakKeyDictionary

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


def validate_memory(memory: Any) -> None:
    """Validate that a memory object supports async add and retrieval."""
    if memory is None:
        return
    has_add = callable(getattr(memory, "add", None))
    has_retrieve = any(
        callable(getattr(memory, attr, None))
        for attr in ("get_messages", "get", "get_summary")
    )
    if not (has_add and has_retrieve):
        raise TypeError(
            "memory must implement async add(message) and one of "
            "get_messages(), get(), or get_summary()."
        )


class MemoryOperationError(RuntimeError):
    """Raised when loading from or persisting to a Memory backend fails."""

    def __init__(self, message: str, *, operation: Literal["load", "save"]) -> None:
        super().__init__(message)
        self.operation = operation


_memory_locks: WeakKeyDictionary[Any, asyncio.Lock] = WeakKeyDictionary()
_fallback_memory_lock: asyncio.Lock | None = None


def _get_memory_lock(memory: Any) -> asyncio.Lock | None:
    """Return a per-instance asyncio.Lock for a Memory object without leaking references."""
    global _fallback_memory_lock
    if memory is None:
        return None
    try:
        lock = _memory_locks.get(memory)
        if lock is None:
            lock = asyncio.Lock()
            _memory_locks[memory] = lock
        return lock
    except TypeError:
        if _fallback_memory_lock is None:
            _fallback_memory_lock = asyncio.Lock()
        return _fallback_memory_lock


async def _load_memory_messages_unlocked(memory: Any) -> list[Message]:
    if hasattr(memory, "get_messages"):
        return list(await memory.get_messages())
    if hasattr(memory, "get"):
        return list(await memory.get())
    if hasattr(memory, "get_summary"):
        summary = await memory.get_summary()
        if summary:
            return [
                Message(
                    role="system",
                    content=f"Summary of earlier conversation:\n{summary}",
                )
            ]
    return []


async def load_memory_messages(memory: Any) -> list[Message]:
    """Retrieve stored context messages from a supported Memory instance."""
    if memory is None:
        return []
    lock = _get_memory_lock(memory)
    try:
        if lock is not None:
            async with lock:
                return await _load_memory_messages_unlocked(memory)
        return await _load_memory_messages_unlocked(memory)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        raise MemoryOperationError(
            f"Failed to load memory context: {exc}", operation="load"
        ) from exc


def merge_memory_history(
    system_messages: Sequence[Message],
    memory_messages: Sequence[Message],
    caller_non_system: Sequence[Message],
) -> tuple[list[Message], list[Message]]:
    """Combine leading system messages, memory context, and caller messages.

    Returns ``(full_history, fallback_without_memory_system)`` where
    ``fallback_without_memory_system`` omits memory-derived system summaries
    so Phase 4C can drop them if needed to protect pinned system/current-turn context.
    """
    mem_system: list[Message] = []
    mem_other: list[Message] = []
    existing_sys_contents = {m.content for m in system_messages}

    for msg in memory_messages:
        if msg.role == "system" and not mem_other:
            if msg.content not in existing_sys_contents:
                mem_system.append(msg)
                existing_sys_contents.add(msg.content)
        else:
            mem_other.append(msg)

    # Deduplicate only when caller_non_system starts with a suffix of mem_other
    # (never content-only deduplication on repeated user turns).
    overlap = 0
    max_overlap = min(len(mem_other), len(caller_non_system))
    for k in range(max_overlap, 0, -1):
        if list(mem_other[-k:]) == list(caller_non_system[:k]):
            # Ensure we don't slice inside a tool-call group
            if caller_non_system[0].role != "tool":
                overlap = k
                break

    deduped_mem = list(mem_other[: len(mem_other) - overlap]) if overlap else list(mem_other)
    full = [*system_messages, *mem_system, *deduped_mem, *caller_non_system]
    without_mem_sys = [*system_messages, *deduped_mem, *caller_non_system]
    return full, without_mem_sys


async def persist_memory_turn(memory: Any, turn_messages: Sequence[Message]) -> None:
    """Persist completed non-system turn messages to Memory, rolling back built-in state on failure."""
    if memory is None or not turn_messages:
        return
    lock = _get_memory_lock(memory)

    async def _persist() -> None:
        stores_structured = hasattr(memory, "get_messages") or hasattr(memory, "get")
        has_msgs = hasattr(memory, "_messages")
        has_summary = hasattr(memory, "_summary")
        prev_msgs = list(memory._messages) if has_msgs else None
        prev_summary = memory._summary if has_summary else None

        def _rollback() -> None:
            if has_msgs and prev_msgs is not None:
                if hasattr(memory._messages, "clear") and hasattr(memory._messages, "extend"):
                    memory._messages.clear()
                    memory._messages.extend(prev_msgs)
            if has_summary:
                memory._summary = prev_summary

        try:
            for msg in turn_messages:
                if msg.role == "system":
                    continue
                if not stores_structured and not (
                    msg.role in ("user", "assistant") and msg.content
                ):
                    continue
                await memory.add(msg)
        except asyncio.CancelledError:
            _rollback()
            raise
        except Exception as exc:
            _rollback()
            raise MemoryOperationError(
                f"Failed to persist memory turn: {exc}", operation="save"
            ) from exc

    if lock is not None:
        async with lock:
            await _persist()
    else:
        await _persist()
