"""Durable execution checkpoints and persistence protocol for SlimStack."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from slimstack.hitl import ApprovalResponse, PendingToolCall
from slimstack.types.messages import Message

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


class InMemoryCheckpointStore:
    """In-memory JSON-serialized CheckpointStore for testing and single-process use."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    async def save(self, checkpoint: InterruptedRunState) -> None:
        self._data[checkpoint.run_id] = checkpoint.model_dump_json()

    async def load(self, run_id: str) -> InterruptedRunState | None:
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
        return self._data.pop(run_id, None) is not None
