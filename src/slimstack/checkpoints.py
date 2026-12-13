"""Durable execution checkpoints and persistence protocol for SlimStack."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from slimstack.hitl import ApprovalResponse, PendingToolCall
from slimstack.types.messages import Message, ToolCall

CHECKPOINT_VERSION = 1

CheckpointStatus = Literal[
    "running",
    "awaiting_approval",
    "resuming",
    "completed",
    "rejected",
    "cancelled",
    "failed",
]

VALID_CHECKPOINT_TRANSITIONS: dict[CheckpointStatus, frozenset[CheckpointStatus]] = {
    "running": frozenset({"awaiting_approval", "completed", "cancelled", "failed"}),
    "awaiting_approval": frozenset({"resuming", "cancelled", "failed"}),
    "resuming": frozenset(
        {"awaiting_approval", "running", "completed", "rejected", "cancelled", "failed"}
    ),
    "completed": frozenset(),
    "rejected": frozenset(),
    "cancelled": frozenset(),
    "failed": frozenset(),
}


class CheckpointError(ValueError):
    """Raised when a checkpoint is missing, corrupted, incompatible, or invalid."""


def validate_checkpoint_transition(
    current: CheckpointStatus,
    target: CheckpointStatus,
) -> None:
    """Validate a checkpoint status transition."""
    allowed = VALID_CHECKPOINT_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise CheckpointError(
            f"Invalid checkpoint state transition: {current!r} -> {target!r}."
        )


VALID_AGENT_STATE_TRANSITIONS: dict[CheckpointStatus, frozenset[CheckpointStatus]] = {
    "running": frozenset({"running", "awaiting_approval", "completed", "cancelled", "failed"}),
    "awaiting_approval": frozenset({"resuming", "cancelled", "failed"}),
    "resuming": frozenset(
        {"running", "awaiting_approval", "completed", "rejected", "cancelled", "failed"}
    ),
    "completed": frozenset({"running", "resuming"}),
    "rejected": frozenset({"running", "resuming"}),
    "cancelled": frozenset({"running", "resuming"}),
    "failed": frozenset({"running", "resuming"}),
}


def validate_agent_state_transition(
    current: CheckpointStatus,
    target: CheckpointStatus,
) -> None:
    """Validate an AgentState status transition."""
    allowed = VALID_AGENT_STATE_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise CheckpointError(
            f"Invalid AgentState transition: {current!r} -> {target!r}."
        )


def compute_tool_schema_hash(schema: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash of a tool's JSON schema."""
    canonical = json.dumps(schema, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_tool_schema_hashes(
    pending_calls: Sequence[PendingToolCall],
    tools: Any,
) -> dict[str, str]:
    """Compute schema hashes for all registered tools in a pending batch."""
    hashes: dict[str, str] = {}
    for p in pending_calls:
        registered = tools.get(p.tool_name)
        if registered is not None:
            hashes[p.tool_name] = compute_tool_schema_hash(registered.schema)
    return hashes


def verify_checkpoint_tools(checkpoint: InterruptedRunState, tools: Any) -> None:
    """Verify every pending tool in a checkpoint is registered and schema-compatible."""
    for pending_call in checkpoint.pending_calls:
        registered = tools.get(pending_call.tool_name)
        if registered is None:
            raise CheckpointError(
                f"Tool {pending_call.tool_name!r} is not registered on this Agent."
            )
        expected_hash = checkpoint.tool_schema_hashes.get(pending_call.tool_name)
        if expected_hash is None:
            raise CheckpointError(
                f"Missing tool schema hash for {pending_call.tool_name!r} in checkpoint."
            )
        if compute_tool_schema_hash(registered.schema) != expected_hash:
            raise CheckpointError(
                f"Tool schema for {pending_call.tool_name!r} has changed "
                "since checkpoint was created."
            )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_utc_timestamp(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty UTC ISO-8601 string.")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a valid ISO-8601 timestamp: {exc}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(f"{field_name} must be timezone-aware in UTC.")
    return value


class AgentState(BaseModel):
    """Immutable, JSON-serializable snapshot of an Agent execution."""

    model_config = ConfigDict(frozen=True)

    checkpoint_version: int = CHECKPOINT_VERSION
    sequence: int = Field(default=0, ge=0)
    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=1)
    status: CheckpointStatus = "running"
    iteration: int = Field(default=0, ge=0)
    messages: tuple[Message, ...] = ()
    turn_messages: tuple[Message, ...] = ()
    pending_tool_calls: tuple[ToolCall, ...] = ()
    completed_tool_results: tuple[tuple[str, Message], ...] = ()
    tool_executions: int = Field(default=0, ge=0)
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)

    @field_validator(
        "checkpoint_version", "sequence", "iteration", "tool_executions", mode="before"
    )
    @classmethod
    def _reject_bool_counts(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Execution counter must be an integer, not bool.")
        return value

    @field_validator("completed_tool_results", mode="before")
    @classmethod
    def _normalize_completed_results(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return tuple(value.items())
        return value

    @field_validator("created_at", "updated_at", mode="after")
    @classmethod
    def _validate_timestamps(cls, value: str, info: Any) -> str:
        return _validate_utc_timestamp(value, info.field_name)

    @model_validator(mode="after")
    def _validate_state_consistency(self) -> AgentState:
        pending_ids: list[str] = []
        seen_pending: set[str] = set()
        for tc in self.pending_tool_calls:
            if tc.id in seen_pending:
                raise ValueError(f"Duplicate pending tool_call_id: {tc.id!r}.")
            seen_pending.add(tc.id)
            pending_ids.append(tc.id)

        seen_completed: set[str] = set()
        for tc_id, msg in self.completed_tool_results:
            if not tc_id:
                raise ValueError("completed_tool_results keys must be non-empty.")
            if tc_id in seen_completed:
                raise ValueError(f"Duplicate completed tool_call_id: {tc_id!r}.")
            if msg.role != "tool":
                raise ValueError(
                    f"completed_tool_results[{tc_id!r}] must have role='tool', got {msg.role!r}."
                )
            if msg.tool_call_id is not None and msg.tool_call_id != tc_id:
                raise ValueError(
                    f"completed_tool_results[{tc_id!r}] message tool_call_id "
                    f"({msg.tool_call_id!r}) does not match key."
                )
            seen_completed.add(tc_id)

        overlap = seen_pending.intersection(seen_completed)
        if overlap:
            raise ValueError(
                f"Tool calls cannot be both pending and completed: {sorted(overlap)}."
            )

        if self.checkpoint_version != CHECKPOINT_VERSION:
            raise CheckpointError(
                f"Unsupported checkpoint_version {self.checkpoint_version}; "
                f"expected {CHECKPOINT_VERSION}."
            )
        if self.status == "awaiting_approval" and not self.pending_tool_calls:
            raise ValueError(
                "AgentState with status='awaiting_approval' must have pending_tool_calls."
            )
        if self.status == "completed" and self.pending_tool_calls:
            raise ValueError(
                "AgentState with status='completed' cannot have pending_tool_calls."
            )
        return self


class InterruptedRunState(BaseModel):
    """Durable, JSON-serializable checkpoint of an interrupted Agent execution."""

    model_config = ConfigDict(frozen=True)

    checkpoint_version: int = CHECKPOINT_VERSION
    pause_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    status: CheckpointStatus = "awaiting_approval"
    iteration: int = Field(ge=1)
    messages: tuple[Message, ...]
    turn_messages: tuple[Message, ...]
    fallback_base: tuple[Message, ...] = ()
    fallback_added: tuple[Message, ...] = ()
    pending_calls: tuple[PendingToolCall, ...] = ()
    completed_tool_results: dict[str, Message] = Field(default_factory=dict)
    resolved_decisions: dict[str, ApprovalResponse] = Field(default_factory=dict)
    tool_executions: int = Field(default=0, ge=0)
    max_iterations: int = Field(default=10, ge=1)
    max_tool_executions: int | None = None
    tool_schema_hashes: dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)

    @model_validator(mode="after")
    def _validate_consistency(self) -> InterruptedRunState:
        if self.checkpoint_version != CHECKPOINT_VERSION:
            raise CheckpointError(
                f"Unsupported checkpoint version: {self.checkpoint_version} "
                f"(expected {CHECKPOINT_VERSION})."
            )
        if self.status == "awaiting_approval" and not self.pending_calls:
            raise CheckpointError(
                "Checkpoint in 'awaiting_approval' state must have at least one pending_call."
            )
        pending_ids = {p.tool_call.id for p in self.pending_calls}
        overlap = pending_ids.intersection(self.completed_tool_results)
        if overlap:
            raise CheckpointError(
                f"Checkpoint has tool_call_ids in both pending_calls and "
                f"completed_tool_results: {sorted(overlap)}."
            )
        return self


@runtime_checkable
class CheckpointStore(Protocol):
    """Persistence protocol for saving, loading, and deleting run checkpoints."""

    async def save(self, checkpoint: InterruptedRunState) -> None:
        """Persist or update a run checkpoint."""
        ...

    async def load(self, run_id: str) -> InterruptedRunState | None:
        """Load a run checkpoint by run_id, or return None if not found."""
        ...

    async def delete(self, run_id: str) -> bool:
        """Delete a checkpoint by run_id, returning True if it existed."""
        ...

    async def save_state(self, state: AgentState) -> None:
        """Persist or update an AgentState checkpoint."""
        ...

    async def load_state(self, run_id: str) -> AgentState | None:
        """Load an AgentState checkpoint by run_id, or return None if not found."""
        ...


class InMemoryCheckpointStore:
    """In-memory JSON-serialized CheckpointStore for testing and single-process use."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}
        self._states: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def save(self, checkpoint: InterruptedRunState) -> None:
        async with self._lock:
            self._data[checkpoint.run_id] = checkpoint.model_dump_json()

    async def load(self, run_id: str) -> InterruptedRunState | None:
        async with self._lock:
            raw = self._data.get(run_id)
        if raw is None:
            return None
        try:
            return InterruptedRunState.model_validate_json(raw)
        except Exception as exc:
            raise CheckpointError(
                f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
            ) from exc

    async def delete(self, run_id: str) -> bool:
        async with self._lock:
            removed_hitl = self._data.pop(run_id, None) is not None
            removed_state = self._states.pop(run_id, None) is not None
            return removed_hitl or removed_state

    async def save_state(self, state: AgentState) -> None:
        if state.checkpoint_version != CHECKPOINT_VERSION:
            raise CheckpointError(
                f"Unsupported checkpoint_version {state.checkpoint_version}; "
                f"expected {CHECKPOINT_VERSION}."
            )
        async with self._lock:
            raw = self._states.get(state.run_id)
            if raw is not None:
                try:
                    existing = AgentState.model_validate_json(raw)
                except CheckpointError:
                    raise
                except Exception as exc:
                    raise CheckpointError(
                        f"Failed to deserialize AgentState for run_id={state.run_id!r}: {exc}"
                    ) from exc
                if state.sequence <= existing.sequence:
                    raise CheckpointError(
                        f"Stale checkpoint sequence {state.sequence} <= {existing.sequence} "
                        f"for run_id={state.run_id!r}."
                    )
                validate_agent_state_transition(existing.status, state.status)
            self._states[state.run_id] = state.model_dump_json()

    async def load_state(self, run_id: str) -> AgentState | None:
        async with self._lock:
            raw = self._states.get(run_id)
        if raw is None:
            return None
        try:
            return AgentState.model_validate_json(raw)
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(
                f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
            ) from exc
