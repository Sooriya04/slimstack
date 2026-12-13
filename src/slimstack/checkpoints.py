"""Durable execution checkpoints and persistence protocol for SlimStack."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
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


class CheckpointSummary(BaseModel):
    """Lightweight metadata summary for a stored AgentState or HITL checkpoint."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    checkpoint_version: int
    status: CheckpointStatus
    iteration: int
    sequence: int = 0
    tool_executions: int = 0
    message_count: int = 0
    pending_tool_count: int = 0
    pause_id: str | None = None
    created_at: str
    updated_at: str


def _validate_pagination(limit: int | None, offset: int) -> None:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer.")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
    ):
        raise ValueError("limit must be a non-negative integer or None.")


def _summarize_agent_state(state: AgentState) -> CheckpointSummary:
    return CheckpointSummary(
        run_id=state.run_id,
        checkpoint_version=state.checkpoint_version,
        status=state.status,
        iteration=state.iteration,
        sequence=state.sequence,
        tool_executions=state.tool_executions,
        message_count=len(state.messages),
        pending_tool_count=len(state.pending_tool_calls),
        pause_id=None,
        created_at=state.created_at,
        updated_at=state.updated_at,
    )


def _summarize_hitl(checkpoint: InterruptedRunState) -> CheckpointSummary:
    return CheckpointSummary(
        run_id=checkpoint.run_id,
        checkpoint_version=checkpoint.checkpoint_version,
        status=checkpoint.status,
        iteration=checkpoint.iteration,
        sequence=0,
        tool_executions=checkpoint.tool_executions,
        message_count=len(checkpoint.messages),
        pending_tool_count=len(checkpoint.pending_calls),
        pause_id=checkpoint.pause_id,
        created_at=checkpoint.created_at,
        updated_at=checkpoint.updated_at,
    )


def _sort_and_paginate_summaries(
    summaries: list[CheckpointSummary],
    *,
    limit: int | None,
    offset: int,
) -> list[CheckpointSummary]:
    summaries.sort(key=lambda s: s.run_id)
    summaries.sort(key=lambda s: s.updated_at, reverse=True)
    if offset:
        summaries = summaries[offset:]
    if limit is not None:
        summaries = summaries[:limit]
    return summaries


PROTECTED_CHECKPOINT_STATUSES: frozenset[CheckpointStatus] = frozenset(
    {"running", "resuming", "awaiting_approval"}
)
TERMINAL_CLEANUP_STATUSES: frozenset[CheckpointStatus] = frozenset(
    {"completed", "rejected", "cancelled", "failed"}
)


def _ensure_deletable_status(
    run_id: str,
    status: CheckpointStatus,
    *,
    force: bool,
) -> None:
    if not force and status in PROTECTED_CHECKPOINT_STATUSES:
        raise CheckpointError(
            f"Cannot delete active or approval-pending checkpoint for "
            f"run_id={run_id!r} (status={status!r}); pass force=True to override."
        )


def _resolve_cleanup_statuses(
    statuses: Collection[CheckpointStatus] | None,
    *,
    force: bool,
) -> frozenset[CheckpointStatus]:
    if statuses is None:
        return TERMINAL_CLEANUP_STATUSES
    target = frozenset(statuses)
    if not force:
        protected = sorted(target & PROTECTED_CHECKPOINT_STATUSES)
        if protected:
            raise CheckpointError(
                f"Cannot cleanup active or approval-pending statuses {protected}; "
                "pass force=True to override."
            )
    return target


class RetentionPolicy(BaseModel):
    """Opt-in retention policy for explicit checkpoint cleanup."""

    model_config = ConfigDict(frozen=True)

    max_age_days: float | None = Field(default=None, ge=0)
    max_terminal_checkpoints: int | None = Field(default=None, ge=0)
    statuses: tuple[CheckpointStatus, ...] = (
        "completed",
        "rejected",
        "cancelled",
        "failed",
    )

    @field_validator("max_age_days", "max_terminal_checkpoints", mode="before")
    @classmethod
    def _reject_bool_limits(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Retention limit must be numeric, not bool.")
        return value

    @field_validator("statuses")
    @classmethod
    def _reject_protected_statuses(
        cls, value: tuple[CheckpointStatus, ...]
    ) -> tuple[CheckpointStatus, ...]:
        protected = sorted(set(value) & PROTECTED_CHECKPOINT_STATUSES)
        if protected:
            raise ValueError(
                f"RetentionPolicy cannot include protected statuses {protected}."
            )
        return value


class CleanupResult(BaseModel):
    """Summary returned by store.cleanup() reporting deleted and retained counts."""

    model_config = ConfigDict(frozen=True)

    deleted_count: int = Field(ge=0)
    retained_count: int = Field(ge=0)
    protected_retained_count: int = Field(ge=0)
    deleted_run_ids: tuple[str, ...] = ()


def _resolve_retention_args(
    *,
    policy: RetentionPolicy | None,
    statuses: Collection[CheckpointStatus] | None,
    max_age_days: float | None,
    max_terminal_checkpoints: int | None,
    force: bool,
) -> tuple[frozenset[CheckpointStatus], float | None, int | None]:
    if policy is not None:
        eff_statuses = statuses if statuses is not None else policy.statuses
        eff_age = max_age_days if max_age_days is not None else policy.max_age_days
        eff_max = (
            max_terminal_checkpoints
            if max_terminal_checkpoints is not None
            else policy.max_terminal_checkpoints
        )
    else:
        eff_statuses = statuses
        eff_age = max_age_days
        eff_max = max_terminal_checkpoints

    if isinstance(eff_age, bool) or (
        eff_age is not None and (not isinstance(eff_age, (int, float)) or eff_age < 0)
    ):
        raise ValueError("max_age_days must be a non-negative number or None.")
    if isinstance(eff_max, bool) or (
        eff_max is not None and (not isinstance(eff_max, int) or eff_max < 0)
    ):
        raise ValueError("max_terminal_checkpoints must be a non-negative integer or None.")

    target = _resolve_cleanup_statuses(eff_statuses, force=force)
    return target, float(eff_age) if eff_age is not None else None, eff_max


def _parse_iso_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _select_retention_deletions(
    entries: Sequence[tuple[str, CheckpointStatus, str]],
    *,
    target_statuses: frozenset[CheckpointStatus],
    max_age_days: float | None,
    max_terminal_checkpoints: int | None,
    now: datetime,
) -> tuple[list[str], int, int]:
    """Partition (run_id, status, updated_at) into deletions and retained counts."""
    now_utc = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
    age_cutoff = timedelta(days=max_age_days) if max_age_days is not None else None
    delete_all_eligible = age_cutoff is None and max_terminal_checkpoints is None

    to_delete: list[str] = []
    remaining_eligible: list[tuple[str, str]] = []
    retained_other = 0
    protected_retained = 0

    for run_id, status, updated_at in entries:
        if status not in target_statuses:
            retained_other += 1
            if status in PROTECTED_CHECKPOINT_STATUSES:
                protected_retained += 1
            continue
        if delete_all_eligible:
            to_delete.append(run_id)
            continue
        if age_cutoff is not None and (now_utc - _parse_iso_utc(updated_at)) >= age_cutoff:
            to_delete.append(run_id)
            continue
        remaining_eligible.append((run_id, updated_at))

    if max_terminal_checkpoints is not None and len(remaining_eligible) > max_terminal_checkpoints:
        remaining_eligible.sort(key=lambda item: item[0])
        remaining_eligible.sort(key=lambda item: item[1], reverse=True)
        for run_id, _ in remaining_eligible[max_terminal_checkpoints:]:
            to_delete.append(run_id)
        kept_eligible = max_terminal_checkpoints
    else:
        kept_eligible = len(remaining_eligible)

    return to_delete, retained_other + kept_eligible, protected_retained


class RunRecoveryInfo(BaseModel):
    """Explicit recovery eligibility and abandonment inspection for an AgentState."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    status: CheckpointStatus
    sequence: int
    iteration: int
    updated_at: str
    inactive_seconds: float = Field(ge=0.0)
    is_abandoned: bool
    resumable: bool
    requires_recover_abandoned: bool
    requires_hitl_approval: bool
    reason: str


def _validate_stale_after(stale_after_seconds: float) -> float:
    if (
        isinstance(stale_after_seconds, bool)
        or not isinstance(stale_after_seconds, (int, float))
        or stale_after_seconds <= 0
    ):
        raise ValueError("stale_after_seconds must be a positive number.")
    return float(stale_after_seconds)


def assess_run_recovery(
    state: AgentState,
    *,
    stale_after_seconds: float = 300.0,
    now: datetime | None = None,
) -> RunRecoveryInfo:
    """Inspect an AgentState for potential abandonment and explicit recovery eligibility."""
    threshold = _validate_stale_after(stale_after_seconds)
    now_dt = now or datetime.now(timezone.utc)
    now_utc = (
        now_dt.replace(tzinfo=timezone.utc)
        if now_dt.tzinfo is None
        else now_dt.astimezone(timezone.utc)
    )
    inactive = max(0.0, (now_utc - _parse_iso_utc(state.updated_at)).total_seconds())

    if state.status == "awaiting_approval":
        return RunRecoveryInfo(
            run_id=state.run_id,
            status=state.status,
            sequence=state.sequence,
            iteration=state.iteration,
            updated_at=state.updated_at,
            inactive_seconds=inactive,
            is_abandoned=False,
            resumable=False,
            requires_recover_abandoned=False,
            requires_hitl_approval=True,
            reason="Awaiting HITL approval; use resume_from_checkpoint().",
        )
    if state.status in ("completed", "rejected"):
        return RunRecoveryInfo(
            run_id=state.run_id,
            status=state.status,
            sequence=state.sequence,
            iteration=state.iteration,
            updated_at=state.updated_at,
            inactive_seconds=inactive,
            is_abandoned=False,
            resumable=False,
            requires_recover_abandoned=False,
            requires_hitl_approval=False,
            reason=f"Terminal status {state.status!r}; not resumable.",
        )
    if state.status in ("failed", "cancelled"):
        return RunRecoveryInfo(
            run_id=state.run_id,
            status=state.status,
            sequence=state.sequence,
            iteration=state.iteration,
            updated_at=state.updated_at,
            inactive_seconds=inactive,
            is_abandoned=False,
            resumable=True,
            requires_recover_abandoned=False,
            requires_hitl_approval=False,
            reason=f"Interrupted ({state.status}); resumable via resume_run().",
        )
    if state.status == "resuming":
        abandoned = inactive >= threshold
        return RunRecoveryInfo(
            run_id=state.run_id,
            status=state.status,
            sequence=state.sequence,
            iteration=state.iteration,
            updated_at=state.updated_at,
            inactive_seconds=inactive,
            is_abandoned=abandoned,
            resumable=abandoned,
            requires_recover_abandoned=True,
            requires_hitl_approval=False,
            reason=(
                f"Potentially abandoned 'resuming' run (inactive {inactive:.1f}s >= "
                f"{threshold:.1f}s); pass recover_abandoned=True to resume_run()."
                if abandoned
                else f"Active 'resuming' run (inactive {inactive:.1f}s < {threshold:.1f}s)."
            ),
        )
    # status == "running"
    abandoned = inactive >= threshold
    return RunRecoveryInfo(
        run_id=state.run_id,
        status=state.status,
        sequence=state.sequence,
        iteration=state.iteration,
        updated_at=state.updated_at,
        inactive_seconds=inactive,
        is_abandoned=abandoned,
        resumable=True,
        requires_recover_abandoned=False,
        requires_hitl_approval=False,
        reason=(
            f"Potentially abandoned 'running' run (inactive {inactive:.1f}s >= "
            f"{threshold:.1f}s); resumable via resume_run()."
            if abandoned
            else f"Active 'running' run (inactive {inactive:.1f}s < {threshold:.1f}s)."
        ),
    )


def _filter_and_paginate_abandoned(
    states: Sequence[AgentState],
    *,
    stale_after_seconds: float,
    now: datetime | None,
    limit: int | None,
    offset: int,
) -> list[RunRecoveryInfo]:
    abandoned: list[RunRecoveryInfo] = []
    for state in states:
        info = assess_run_recovery(
            state, stale_after_seconds=stale_after_seconds, now=now
        )
        if info.is_abandoned:
            abandoned.append(info)
    abandoned.sort(key=lambda r: r.run_id)
    abandoned.sort(key=lambda r: r.updated_at, reverse=True)
    if offset:
        abandoned = abandoned[offset:]
    if limit is not None:
        abandoned = abandoned[:limit]
    return abandoned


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

    async def list_states(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CheckpointSummary]:
        """List lightweight metadata for stored AgentState checkpoints."""
        _validate_pagination(limit, offset)
        async with self._lock:
            raw_items = list(self._states.items())
        summaries: list[CheckpointSummary] = []
        for run_id, raw in raw_items:
            try:
                state = AgentState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
                ) from exc
            if status is None or state.status == status:
                summaries.append(_summarize_agent_state(state))
        return _sort_and_paginate_summaries(summaries, limit=limit, offset=offset)

    async def list_checkpoints(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CheckpointSummary]:
        """List lightweight metadata for stored HITL InterruptedRunState checkpoints."""
        _validate_pagination(limit, offset)
        async with self._lock:
            raw_items = list(self._data.items())
        summaries: list[CheckpointSummary] = []
        for run_id, raw in raw_items:
            try:
                cp = InterruptedRunState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                ) from exc
            if status is None or cp.status == status:
                summaries.append(_summarize_hitl(cp))
        return _sort_and_paginate_summaries(summaries, limit=limit, offset=offset)

    async def delete_run(
        self,
        run_id: str,
        *,
        force: bool = False,
        include_hitl: bool = True,
    ) -> bool:
        """Delete a run's AgentState (and optionally HITL checkpoint), protecting active states."""
        async with self._lock:
            raw_state = self._states.get(run_id)
            raw_hitl = self._data.get(run_id) if include_hitl else None
            if raw_state is None and raw_hitl is None:
                return False
            if raw_state is not None:
                try:
                    state = AgentState.model_validate_json(raw_state)
                except CheckpointError:
                    raise
                except Exception as exc:
                    raise CheckpointError(
                        f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
                    ) from exc
                _ensure_deletable_status(run_id, state.status, force=force)
            if raw_hitl is not None:
                try:
                    cp = InterruptedRunState.model_validate_json(raw_hitl)
                except CheckpointError:
                    raise
                except Exception as exc:
                    raise CheckpointError(
                        f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                    ) from exc
                _ensure_deletable_status(run_id, cp.status, force=force)
            removed_state = self._states.pop(run_id, None) is not None
            removed_hitl = self._data.pop(run_id, None) is not None if include_hitl else False
            return removed_state or removed_hitl

    async def delete_hitl_checkpoint(
        self,
        run_id: str,
        *,
        force: bool = False,
    ) -> bool:
        """Delete only the HITL InterruptedRunState for run_id, protecting active states."""
        async with self._lock:
            raw_hitl = self._data.get(run_id)
            if raw_hitl is None:
                return False
            try:
                cp = InterruptedRunState.model_validate_json(raw_hitl)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                ) from exc
            _ensure_deletable_status(run_id, cp.status, force=force)
            return self._data.pop(run_id, None) is not None

    async def cleanup(
        self,
        *,
        statuses: Collection[CheckpointStatus] | None = None,
        max_age_days: float | None = None,
        max_terminal_checkpoints: int | None = None,
        policy: RetentionPolicy | None = None,
        now: datetime | None = None,
        force: bool = False,
    ) -> CleanupResult:
        """Delete checkpoints matching retention criteria, never touching protected states."""
        target, eff_age, eff_max = _resolve_retention_args(
            policy=policy,
            statuses=statuses,
            max_age_days=max_age_days,
            max_terminal_checkpoints=max_terminal_checkpoints,
            force=force,
        )
        now_dt = now or datetime.now(timezone.utc)
        async with self._lock:
            state_entries = [
                (rid, s.status, s.updated_at)
                for rid, raw in self._states.items()
                for s in (AgentState.model_validate_json(raw),)
            ]
            hitl_entries = [
                (rid, c.status, c.updated_at)
                for rid, raw in self._data.items()
                for c in (InterruptedRunState.model_validate_json(raw),)
            ]
            del_states, ret_states, prot_states = _select_retention_deletions(
                state_entries,
                target_statuses=target,
                max_age_days=eff_age,
                max_terminal_checkpoints=eff_max,
                now=now_dt,
            )
            del_hitl, ret_hitl, prot_hitl = _select_retention_deletions(
                hitl_entries,
                target_statuses=target,
                max_age_days=eff_age,
                max_terminal_checkpoints=eff_max,
                now=now_dt,
            )
            for rid in del_states:
                self._states.pop(rid, None)
            for rid in del_hitl:
                self._data.pop(rid, None)
            return CleanupResult(
                deleted_count=len(del_states) + len(del_hitl),
                retained_count=ret_states + ret_hitl,
                protected_retained_count=prot_states + prot_hitl,
                deleted_run_ids=tuple(dict.fromkeys([*del_states, *del_hitl])),
            )

    async def list_abandoned_runs(
        self,
        *,
        stale_after_seconds: float = 300.0,
        now: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[RunRecoveryInfo]:
        """Inspect potentially abandoned 'running' or 'resuming' AgentState runs."""
        _validate_stale_after(stale_after_seconds)
        _validate_pagination(limit, offset)
        async with self._lock:
            states = [
                AgentState.model_validate_json(raw) for raw in self._states.values()
            ]
        return _filter_and_paginate_abandoned(
            states,
            stale_after_seconds=stale_after_seconds,
            now=now,
            limit=limit,
            offset=offset,
        )


class JSONLCheckpointStore:
    """Append-only JSONL CheckpointStore for lightweight local single-process use.

    Concurrency & recovery guarantees:
    - Protected by an in-process ``asyncio.Lock``; safe for concurrent async tasks
      within a single process. Does NOT provide cross-process or distributed locking.
    - Uses byte-offset indexing so ordinary ``load``, ``load_state``, ``save``,
      ``save_state``, and ``delete`` operations avoid scanning the full file.
    - Incomplete trailing lines (without a terminating newline, e.g. from a mid-write
      crash) are ignored on index load so earlier committed records remain intact.
    - Complete lines containing malformed JSON or unsupported versions raise
      ``CheckpointError`` rather than being silently discarded.
    """

    def __init__(self, directory: str | Path = "./checkpoints") -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._agent_file = self.directory / "agent_states.jsonl"
        self._hitl_file = self.directory / "hitl_states.jsonl"
        self._lock = asyncio.Lock()
        self._agent_offsets: dict[str, int] | None = None
        self._hitl_offsets: dict[str, int] | None = None

    @staticmethod
    def _scan_index(path: Path) -> dict[str, int]:
        offsets: dict[str, int] = {}
        if not path.exists():
            return offsets
        with path.open("rb") as f:
            while True:
                pos = f.tell()
                raw_line = f.readline()
                if not raw_line:
                    break
                # Ignore an incomplete trailing line caused by a crash mid-append.
                if not raw_line.endswith(b"\n"):
                    break
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped.decode("utf-8"))
                except Exception as exc:
                    raise CheckpointError(
                        f"Corrupted JSONL record in {path.name} at offset {pos}: {exc}"
                    ) from exc
                if not isinstance(record, dict) or not isinstance(
                    record.get("run_id"), str
                ):
                    raise CheckpointError(
                        f"Invalid JSONL checkpoint record in {path.name} at offset {pos}."
                    )
                run_id = record["run_id"]
                if record.get("__deleted__") is True:
                    offsets.pop(run_id, None)
                else:
                    offsets[run_id] = pos
        return offsets

    @staticmethod
    def _read_line_at(path: Path, offset: int) -> str:
        with path.open("rb") as f:
            f.seek(offset)
            raw_line = f.readline()
        return raw_line.decode("utf-8").strip()

    @staticmethod
    def _append_line(path: Path, payload: str) -> int:
        data = payload.encode("utf-8") + b"\n"
        with path.open("ab") as f:
            pos = f.tell()
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return pos

    def _ensure_indexes_sync(self) -> tuple[dict[str, int], dict[str, int]]:
        if self._agent_offsets is None:
            self._agent_offsets = self._scan_index(self._agent_file)
        if self._hitl_offsets is None:
            self._hitl_offsets = self._scan_index(self._hitl_file)
        return self._agent_offsets, self._hitl_offsets

    def _save_hitl_sync(self, checkpoint: InterruptedRunState) -> None:
        _, hitl_offsets = self._ensure_indexes_sync()
        pos = self._append_line(self._hitl_file, checkpoint.model_dump_json())
        hitl_offsets[checkpoint.run_id] = pos

    def _load_hitl_sync(self, run_id: str) -> InterruptedRunState | None:
        _, hitl_offsets = self._ensure_indexes_sync()
        offset = hitl_offsets.get(run_id)
        if offset is None:
            return None
        raw = self._read_line_at(self._hitl_file, offset)
        try:
            return InterruptedRunState.model_validate_json(raw)
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(
                f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
            ) from exc

    def _save_state_sync(self, state: AgentState) -> None:
        if state.checkpoint_version != CHECKPOINT_VERSION:
            raise CheckpointError(
                f"Unsupported checkpoint_version {state.checkpoint_version}; "
                f"expected {CHECKPOINT_VERSION}."
            )
        agent_offsets, _ = self._ensure_indexes_sync()
        existing_offset = agent_offsets.get(state.run_id)
        if existing_offset is not None:
            raw = self._read_line_at(self._agent_file, existing_offset)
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
        pos = self._append_line(self._agent_file, state.model_dump_json())
        agent_offsets[state.run_id] = pos

    def _load_state_sync(self, run_id: str) -> AgentState | None:
        agent_offsets, _ = self._ensure_indexes_sync()
        offset = agent_offsets.get(run_id)
        if offset is None:
            return None
        raw = self._read_line_at(self._agent_file, offset)
        try:
            return AgentState.model_validate_json(raw)
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(
                f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
            ) from exc

    async def list_states(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CheckpointSummary]:
        """List lightweight metadata for stored AgentState checkpoints."""
        _validate_pagination(limit, offset)
        async with self._lock:
            raw_items = list(self._states.items())
        summaries: list[CheckpointSummary] = []
        for run_id, raw in raw_items:
            try:
                state = AgentState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
                ) from exc
            if status is None or state.status == status:
                summaries.append(_summarize_agent_state(state))
        return _sort_and_paginate_summaries(summaries, limit=limit, offset=offset)

    async def list_checkpoints(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CheckpointSummary]:
        """List lightweight metadata for stored HITL InterruptedRunState checkpoints."""
        _validate_pagination(limit, offset)
        async with self._lock:
            raw_items = list(self._data.items())
        summaries: list[CheckpointSummary] = []
        for run_id, raw in raw_items:
            try:
                cp = InterruptedRunState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                ) from exc
            if status is None or cp.status == status:
                summaries.append(_summarize_hitl(cp))
        return _sort_and_paginate_summaries(summaries, limit=limit, offset=offset)

    async def delete_run(
        self,
        run_id: str,
        *,
        force: bool = False,
        include_hitl: bool = True,
    ) -> bool:
        """Delete a run's AgentState (and optionally HITL checkpoint), protecting active states."""
        async with self._lock:
            raw_state = self._states.get(run_id)
            raw_hitl = self._data.get(run_id) if include_hitl else None
            if raw_state is None and raw_hitl is None:
                return False
            if raw_state is not None:
                try:
                    state = AgentState.model_validate_json(raw_state)
                except CheckpointError:
                    raise
                except Exception as exc:
                    raise CheckpointError(
                        f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
                    ) from exc
                _ensure_deletable_status(run_id, state.status, force=force)
            if raw_hitl is not None:
                try:
                    cp = InterruptedRunState.model_validate_json(raw_hitl)
                except CheckpointError:
                    raise
                except Exception as exc:
                    raise CheckpointError(
                        f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                    ) from exc
                _ensure_deletable_status(run_id, cp.status, force=force)
            removed_state = self._states.pop(run_id, None) is not None
            removed_hitl = self._data.pop(run_id, None) is not None if include_hitl else False
            return removed_state or removed_hitl

    async def delete_hitl_checkpoint(
        self,
        run_id: str,
        *,
        force: bool = False,
    ) -> bool:
        """Delete only the HITL InterruptedRunState for run_id, protecting active states."""
        async with self._lock:
            raw_hitl = self._data.get(run_id)
            if raw_hitl is None:
                return False
            try:
                cp = InterruptedRunState.model_validate_json(raw_hitl)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                ) from exc
            _ensure_deletable_status(run_id, cp.status, force=force)
            return self._data.pop(run_id, None) is not None

    async def cleanup(
        self,
        *,
        statuses: Collection[CheckpointStatus] | None = None,
        max_age_days: float | None = None,
        max_terminal_checkpoints: int | None = None,
        policy: RetentionPolicy | None = None,
        now: datetime | None = None,
        force: bool = False,
    ) -> CleanupResult:
        """Delete checkpoints matching retention criteria, never touching protected states."""
        target, eff_age, eff_max = _resolve_retention_args(
            policy=policy,
            statuses=statuses,
            max_age_days=max_age_days,
            max_terminal_checkpoints=max_terminal_checkpoints,
            force=force,
        )
        now_dt = now or datetime.now(timezone.utc)
        async with self._lock:
            state_entries = [
                (rid, s.status, s.updated_at)
                for rid, raw in self._states.items()
                for s in (AgentState.model_validate_json(raw),)
            ]
            hitl_entries = [
                (rid, c.status, c.updated_at)
                for rid, raw in self._data.items()
                for c in (InterruptedRunState.model_validate_json(raw),)
            ]
            del_states, ret_states, prot_states = _select_retention_deletions(
                state_entries,
                target_statuses=target,
                max_age_days=eff_age,
                max_terminal_checkpoints=eff_max,
                now=now_dt,
            )
            del_hitl, ret_hitl, prot_hitl = _select_retention_deletions(
                hitl_entries,
                target_statuses=target,
                max_age_days=eff_age,
                max_terminal_checkpoints=eff_max,
                now=now_dt,
            )
            for rid in del_states:
                self._states.pop(rid, None)
            for rid in del_hitl:
                self._data.pop(rid, None)
            return CleanupResult(
                deleted_count=len(del_states) + len(del_hitl),
                retained_count=ret_states + ret_hitl,
                protected_retained_count=prot_states + prot_hitl,
                deleted_run_ids=tuple(dict.fromkeys([*del_states, *del_hitl])),
            )

    async def list_abandoned_runs(
        self,
        *,
        stale_after_seconds: float = 300.0,
        now: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[RunRecoveryInfo]:
        """Inspect potentially abandoned 'running' or 'resuming' AgentState runs."""
        _validate_stale_after(stale_after_seconds)
        _validate_pagination(limit, offset)
        async with self._lock:
            states = [
                AgentState.model_validate_json(raw) for raw in self._states.values()
            ]
        return _filter_and_paginate_abandoned(
            states,
            stale_after_seconds=stale_after_seconds,
            now=now,
            limit=limit,
            offset=offset,
        )

    def _delete_sync(self, run_id: str) -> bool:
        agent_offsets, hitl_offsets = self._ensure_indexes_sync()
        removed = False
        tombstone = json.dumps({"run_id": run_id, "__deleted__": True})
        if run_id in hitl_offsets:
            self._append_line(self._hitl_file, tombstone)
            hitl_offsets.pop(run_id, None)
            removed = True
        if run_id in agent_offsets:
            self._append_line(self._agent_file, tombstone)
            agent_offsets.pop(run_id, None)
            removed = True
        return removed

    async def save(self, checkpoint: InterruptedRunState) -> None:
        async with self._lock:
            await asyncio.to_thread(self._save_hitl_sync, checkpoint)

    async def load(self, run_id: str) -> InterruptedRunState | None:
        async with self._lock:
            return await asyncio.to_thread(self._load_hitl_sync, run_id)

    async def save_state(self, state: AgentState) -> None:
        async with self._lock:
            await asyncio.to_thread(self._save_state_sync, state)

    async def load_state(self, run_id: str) -> AgentState | None:
        async with self._lock:
            return await asyncio.to_thread(self._load_state_sync, run_id)

    async def delete(self, run_id: str) -> bool:
        async with self._lock:
            return await asyncio.to_thread(self._delete_sync, run_id)

    def _list_states_sync(self, status: CheckpointStatus | None) -> list[CheckpointSummary]:
        agent_offsets, _ = self._ensure_indexes_sync()
        summaries: list[CheckpointSummary] = []
        for run_id, pos in agent_offsets.items():
            raw = self._read_line_at(self._agent_file, pos)
            try:
                state = AgentState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
                ) from exc
            if status is None or state.status == status:
                summaries.append(_summarize_agent_state(state))
        return summaries

    def _list_checkpoints_sync(
        self, status: CheckpointStatus | None
    ) -> list[CheckpointSummary]:
        _, hitl_offsets = self._ensure_indexes_sync()
        summaries: list[CheckpointSummary] = []
        for run_id, pos in hitl_offsets.items():
            raw = self._read_line_at(self._hitl_file, pos)
            try:
                cp = InterruptedRunState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                ) from exc
            if status is None or cp.status == status:
                summaries.append(_summarize_hitl(cp))
        return summaries

    async def list_states(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CheckpointSummary]:
        """List lightweight metadata for stored AgentState checkpoints."""
        _validate_pagination(limit, offset)
        async with self._lock:
            summaries = await asyncio.to_thread(self._list_states_sync, status)
        return _sort_and_paginate_summaries(summaries, limit=limit, offset=offset)

    async def list_checkpoints(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CheckpointSummary]:
        """List lightweight metadata for stored HITL InterruptedRunState checkpoints."""
        _validate_pagination(limit, offset)
        async with self._lock:
            summaries = await asyncio.to_thread(self._list_checkpoints_sync, status)
        return _sort_and_paginate_summaries(summaries, limit=limit, offset=offset)

    def _delete_run_sync(
        self,
        run_id: str,
        *,
        force: bool,
        include_hitl: bool,
    ) -> bool:
        agent_offsets, hitl_offsets = self._ensure_indexes_sync()
        state_pos = agent_offsets.get(run_id)
        hitl_pos = hitl_offsets.get(run_id) if include_hitl else None
        if state_pos is None and hitl_pos is None:
            return False
        if state_pos is not None:
            raw = self._read_line_at(self._agent_file, state_pos)
            try:
                state = AgentState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
                ) from exc
            _ensure_deletable_status(run_id, state.status, force=force)
        if hitl_pos is not None:
            raw = self._read_line_at(self._hitl_file, hitl_pos)
            try:
                cp = InterruptedRunState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                ) from exc
            _ensure_deletable_status(run_id, cp.status, force=force)
        tombstone = json.dumps({"run_id": run_id, "__deleted__": True})
        removed = False
        if state_pos is not None:
            self._append_line(self._agent_file, tombstone)
            agent_offsets.pop(run_id, None)
            removed = True
        if hitl_pos is not None:
            self._append_line(self._hitl_file, tombstone)
            hitl_offsets.pop(run_id, None)
            removed = True
        return removed

    def _delete_hitl_sync(self, run_id: str, *, force: bool) -> bool:
        _, hitl_offsets = self._ensure_indexes_sync()
        hitl_pos = hitl_offsets.get(run_id)
        if hitl_pos is None:
            return False
        raw = self._read_line_at(self._hitl_file, hitl_pos)
        try:
            cp = InterruptedRunState.model_validate_json(raw)
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(
                f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
            ) from exc
        _ensure_deletable_status(run_id, cp.status, force=force)
        tombstone = json.dumps({"run_id": run_id, "__deleted__": True})
        self._append_line(self._hitl_file, tombstone)
        hitl_offsets.pop(run_id, None)
        return True

    def _cleanup_sync(
        self,
        target: frozenset[CheckpointStatus],
        *,
        max_age_days: float | None,
        max_terminal_checkpoints: int | None,
        now: datetime,
    ) -> CleanupResult:
        agent_offsets, hitl_offsets = self._ensure_indexes_sync()
        state_entries: list[tuple[str, CheckpointStatus, str]] = []
        for run_id, pos in agent_offsets.items():
            s = AgentState.model_validate_json(self._read_line_at(self._agent_file, pos))
            state_entries.append((run_id, s.status, s.updated_at))

        hitl_entries: list[tuple[str, CheckpointStatus, str]] = []
        for run_id, pos in hitl_offsets.items():
            c = InterruptedRunState.model_validate_json(
                self._read_line_at(self._hitl_file, pos)
            )
            hitl_entries.append((run_id, c.status, c.updated_at))

        del_states, ret_states, prot_states = _select_retention_deletions(
            state_entries,
            target_statuses=target,
            max_age_days=max_age_days,
            max_terminal_checkpoints=max_terminal_checkpoints,
            now=now,
        )
        del_hitl, ret_hitl, prot_hitl = _select_retention_deletions(
            hitl_entries,
            target_statuses=target,
            max_age_days=max_age_days,
            max_terminal_checkpoints=max_terminal_checkpoints,
            now=now,
        )
        for rid in del_states:
            self._append_line(
                self._agent_file, json.dumps({"run_id": rid, "__deleted__": True})
            )
            agent_offsets.pop(rid, None)
        for rid in del_hitl:
            self._append_line(
                self._hitl_file, json.dumps({"run_id": rid, "__deleted__": True})
            )
            hitl_offsets.pop(rid, None)
        return CleanupResult(
            deleted_count=len(del_states) + len(del_hitl),
            retained_count=ret_states + ret_hitl,
            protected_retained_count=prot_states + prot_hitl,
            deleted_run_ids=tuple(dict.fromkeys([*del_states, *del_hitl])),
        )

    async def delete_run(
        self,
        run_id: str,
        *,
        force: bool = False,
        include_hitl: bool = True,
    ) -> bool:
        """Delete a run's AgentState (and optionally HITL checkpoint) via tombstones."""
        async with self._lock:
            return await asyncio.to_thread(
                self._delete_run_sync,
                run_id,
                force=force,
                include_hitl=include_hitl,
            )

    async def delete_hitl_checkpoint(
        self,
        run_id: str,
        *,
        force: bool = False,
    ) -> bool:
        """Delete only the HITL InterruptedRunState for run_id via tombstone."""
        async with self._lock:
            return await asyncio.to_thread(
                self._delete_hitl_sync, run_id, force=force
            )

    async def cleanup(
        self,
        *,
        statuses: Collection[CheckpointStatus] | None = None,
        max_age_days: float | None = None,
        max_terminal_checkpoints: int | None = None,
        policy: RetentionPolicy | None = None,
        now: datetime | None = None,
        force: bool = False,
    ) -> CleanupResult:
        """Append tombstones for checkpoints matching retention criteria.

        Note: Append-only tombstones grow ``agent_states.jsonl`` / ``hitl_states.jsonl``
        across repeated cleanups; future compaction can rewrite live records.
        """
        target, eff_age, eff_max = _resolve_retention_args(
            policy=policy,
            statuses=statuses,
            max_age_days=max_age_days,
            max_terminal_checkpoints=max_terminal_checkpoints,
            force=force,
        )
        now_dt = now or datetime.now(timezone.utc)
        async with self._lock:
            return await asyncio.to_thread(
                self._cleanup_sync,
                target,
                max_age_days=eff_age,
                max_terminal_checkpoints=eff_max,
                now=now_dt,
            )

    def _list_abandoned_sync(self) -> list[AgentState]:
        agent_offsets, _ = self._ensure_indexes_sync()
        states: list[AgentState] = []
        for run_id, pos in agent_offsets.items():
            raw = self._read_line_at(self._agent_file, pos)
            state = AgentState.model_validate_json(raw)
            if state.status in ("running", "resuming"):
                states.append(state)
        return states

    async def list_abandoned_runs(
        self,
        *,
        stale_after_seconds: float = 300.0,
        now: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[RunRecoveryInfo]:
        """Inspect potentially abandoned 'running' or 'resuming' AgentState runs."""
        _validate_stale_after(stale_after_seconds)
        _validate_pagination(limit, offset)
        async with self._lock:
            states = await asyncio.to_thread(self._list_abandoned_sync)
        return _filter_and_paginate_abandoned(
            states,
            stale_after_seconds=stale_after_seconds,
            now=now,
            limit=limit,
            offset=offset,
        )


class SQLiteCheckpointStore:
    """SQLite-backed CheckpointStore using Python's stdlib sqlite3 via asyncio.to_thread.

    Concurrency & recovery guarantees:
    - Non-blocking on the event loop: all sqlite3 I/O runs in ``asyncio.to_thread()``.
    - Atomic ``BEGIN IMMEDIATE`` write transactions with ``PRAGMA journal_mode=WAL``,
      ``PRAGMA synchronous=FULL``, and ``PRAGMA busy_timeout=5000``.
    - Enforces ``checkpoint_version``, monotonic ``sequence``, and state transitions
      atomically inside the write transaction.
    - Supports cross-instance and cross-process contention on the same database file
      (with at-least-once semantics for external tools).
    """

    def __init__(self, path: str | Path = "./checkpoints.db") -> None:
        self._is_memory = str(path) == ":memory:"
        if self._is_memory:
            self.path: Path | str = ":memory:"
            db_target = ":memory:"
        else:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self.path = p
            db_target = str(p)

        self._async_lock = asyncio.Lock()
        self._db_lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(
            db_target,
            check_same_thread=False,
            isolation_level=None,
        )
        self._init_schema()

    def _init_schema(self) -> None:
        with self._db_lock:
            cur = self._conn.cursor()
            if not self._is_memory:
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=FULL;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_checkpoints (
                    run_id TEXT PRIMARY KEY,
                    checkpoint_version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_state_checkpoints (
                    run_id TEXT PRIMARY KEY,
                    checkpoint_version INTEGER NOT NULL,
                    sequence INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_agent_states_status "
                "ON agent_state_checkpoints(status);"
            )

    def _ensure_open(self) -> None:
        if self._closed:
            raise CheckpointError("SQLiteCheckpointStore is closed.")

    def _save_hitl_sync(self, checkpoint: InterruptedRunState) -> None:
        with self._db_lock:
            self._ensure_open()
            payload = checkpoint.model_dump_json()
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE;")
                cur.execute(
                    """
                    INSERT INTO hitl_checkpoints (
                        run_id, checkpoint_version, status, payload_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        checkpoint_version = excluded.checkpoint_version,
                        status = excluded.status,
                        payload_json = excluded.payload_json,
                        created_at = excluded.created_at,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        checkpoint.run_id,
                        checkpoint.checkpoint_version,
                        checkpoint.status,
                        payload,
                        checkpoint.created_at,
                        checkpoint.updated_at,
                    ),
                )
                cur.execute("COMMIT;")
            except CheckpointError:
                cur.execute("ROLLBACK;")
                raise
            except Exception as exc:
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise CheckpointError(
                    f"Failed to save HITL checkpoint for run_id={checkpoint.run_id!r}: {exc}"
                ) from exc

    def _load_hitl_sync(self, run_id: str) -> InterruptedRunState | None:
        with self._db_lock:
            self._ensure_open()
            try:
                row = self._conn.execute(
                    "SELECT payload_json FROM hitl_checkpoints WHERE run_id = ?;",
                    (run_id,),
                ).fetchone()
            except sqlite3.Error as exc:
                raise CheckpointError(
                    f"Failed to load HITL checkpoint for run_id={run_id!r}: {exc}"
                ) from exc
        if row is None:
            return None
        try:
            return InterruptedRunState.model_validate_json(row[0])
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(
                f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
            ) from exc

    def _save_state_sync(self, state: AgentState) -> None:
        if state.checkpoint_version != CHECKPOINT_VERSION:
            raise CheckpointError(
                f"Unsupported checkpoint_version {state.checkpoint_version}; "
                f"expected {CHECKPOINT_VERSION}."
            )
        with self._db_lock:
            self._ensure_open()
            payload = state.model_dump_json()
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE;")
                row = cur.execute(
                    "SELECT sequence, status, payload_json "
                    "FROM agent_state_checkpoints WHERE run_id = ?;",
                    (state.run_id,),
                ).fetchone()
                if row is not None:
                    try:
                        existing = AgentState.model_validate_json(row[2])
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
                cur.execute(
                    """
                    INSERT INTO agent_state_checkpoints (
                        run_id, checkpoint_version, sequence, status, payload_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        checkpoint_version = excluded.checkpoint_version,
                        sequence = excluded.sequence,
                        status = excluded.status,
                        payload_json = excluded.payload_json,
                        created_at = excluded.created_at,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        state.run_id,
                        state.checkpoint_version,
                        state.sequence,
                        state.status,
                        payload,
                        state.created_at,
                        state.updated_at,
                    ),
                )
                cur.execute("COMMIT;")
            except CheckpointError:
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            except Exception as exc:
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise CheckpointError(
                    f"Failed to save AgentState for run_id={state.run_id!r}: {exc}"
                ) from exc

    def _load_state_sync(self, run_id: str) -> AgentState | None:
        with self._db_lock:
            self._ensure_open()
            try:
                row = self._conn.execute(
                    "SELECT payload_json FROM agent_state_checkpoints WHERE run_id = ?;",
                    (run_id,),
                ).fetchone()
            except sqlite3.Error as exc:
                raise CheckpointError(
                    f"Failed to load AgentState for run_id={run_id!r}: {exc}"
                ) from exc
        if row is None:
            return None
        try:
            return AgentState.model_validate_json(row[0])
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(
                f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
            ) from exc

    async def list_states(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CheckpointSummary]:
        """List lightweight metadata for stored AgentState checkpoints."""
        _validate_pagination(limit, offset)
        async with self._lock:
            raw_items = list(self._states.items())
        summaries: list[CheckpointSummary] = []
        for run_id, raw in raw_items:
            try:
                state = AgentState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
                ) from exc
            if status is None or state.status == status:
                summaries.append(_summarize_agent_state(state))
        return _sort_and_paginate_summaries(summaries, limit=limit, offset=offset)

    async def list_checkpoints(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CheckpointSummary]:
        """List lightweight metadata for stored HITL InterruptedRunState checkpoints."""
        _validate_pagination(limit, offset)
        async with self._lock:
            raw_items = list(self._data.items())
        summaries: list[CheckpointSummary] = []
        for run_id, raw in raw_items:
            try:
                cp = InterruptedRunState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                ) from exc
            if status is None or cp.status == status:
                summaries.append(_summarize_hitl(cp))
        return _sort_and_paginate_summaries(summaries, limit=limit, offset=offset)

    async def delete_run(
        self,
        run_id: str,
        *,
        force: bool = False,
        include_hitl: bool = True,
    ) -> bool:
        """Delete a run's AgentState (and optionally HITL checkpoint), protecting active states."""
        async with self._lock:
            raw_state = self._states.get(run_id)
            raw_hitl = self._data.get(run_id) if include_hitl else None
            if raw_state is None and raw_hitl is None:
                return False
            if raw_state is not None:
                try:
                    state = AgentState.model_validate_json(raw_state)
                except CheckpointError:
                    raise
                except Exception as exc:
                    raise CheckpointError(
                        f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
                    ) from exc
                _ensure_deletable_status(run_id, state.status, force=force)
            if raw_hitl is not None:
                try:
                    cp = InterruptedRunState.model_validate_json(raw_hitl)
                except CheckpointError:
                    raise
                except Exception as exc:
                    raise CheckpointError(
                        f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                    ) from exc
                _ensure_deletable_status(run_id, cp.status, force=force)
            removed_state = self._states.pop(run_id, None) is not None
            removed_hitl = self._data.pop(run_id, None) is not None if include_hitl else False
            return removed_state or removed_hitl

    async def delete_hitl_checkpoint(
        self,
        run_id: str,
        *,
        force: bool = False,
    ) -> bool:
        """Delete only the HITL InterruptedRunState for run_id, protecting active states."""
        async with self._lock:
            raw_hitl = self._data.get(run_id)
            if raw_hitl is None:
                return False
            try:
                cp = InterruptedRunState.model_validate_json(raw_hitl)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                ) from exc
            _ensure_deletable_status(run_id, cp.status, force=force)
            return self._data.pop(run_id, None) is not None

    async def cleanup(
        self,
        *,
        statuses: Collection[CheckpointStatus] | None = None,
        max_age_days: float | None = None,
        max_terminal_checkpoints: int | None = None,
        policy: RetentionPolicy | None = None,
        now: datetime | None = None,
        force: bool = False,
    ) -> CleanupResult:
        """Delete checkpoints matching retention criteria, never touching protected states."""
        target, eff_age, eff_max = _resolve_retention_args(
            policy=policy,
            statuses=statuses,
            max_age_days=max_age_days,
            max_terminal_checkpoints=max_terminal_checkpoints,
            force=force,
        )
        now_dt = now or datetime.now(timezone.utc)
        async with self._lock:
            state_entries = [
                (rid, s.status, s.updated_at)
                for rid, raw in self._states.items()
                for s in (AgentState.model_validate_json(raw),)
            ]
            hitl_entries = [
                (rid, c.status, c.updated_at)
                for rid, raw in self._data.items()
                for c in (InterruptedRunState.model_validate_json(raw),)
            ]
            del_states, ret_states, prot_states = _select_retention_deletions(
                state_entries,
                target_statuses=target,
                max_age_days=eff_age,
                max_terminal_checkpoints=eff_max,
                now=now_dt,
            )
            del_hitl, ret_hitl, prot_hitl = _select_retention_deletions(
                hitl_entries,
                target_statuses=target,
                max_age_days=eff_age,
                max_terminal_checkpoints=eff_max,
                now=now_dt,
            )
            for rid in del_states:
                self._states.pop(rid, None)
            for rid in del_hitl:
                self._data.pop(rid, None)
            return CleanupResult(
                deleted_count=len(del_states) + len(del_hitl),
                retained_count=ret_states + ret_hitl,
                protected_retained_count=prot_states + prot_hitl,
                deleted_run_ids=tuple(dict.fromkeys([*del_states, *del_hitl])),
            )

    async def list_abandoned_runs(
        self,
        *,
        stale_after_seconds: float = 300.0,
        now: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[RunRecoveryInfo]:
        """Inspect potentially abandoned 'running' or 'resuming' AgentState runs."""
        _validate_stale_after(stale_after_seconds)
        _validate_pagination(limit, offset)
        async with self._lock:
            states = [
                AgentState.model_validate_json(raw) for raw in self._states.values()
            ]
        return _filter_and_paginate_abandoned(
            states,
            stale_after_seconds=stale_after_seconds,
            now=now,
            limit=limit,
            offset=offset,
        )

    def _delete_sync(self, run_id: str) -> bool:
        with self._db_lock:
            self._ensure_open()
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE;")
                c1 = cur.execute(
                    "DELETE FROM hitl_checkpoints WHERE run_id = ?;",
                    (run_id,),
                ).rowcount
                c2 = cur.execute(
                    "DELETE FROM agent_state_checkpoints WHERE run_id = ?;",
                    (run_id,),
                ).rowcount
                cur.execute("COMMIT;")
                return (c1 + c2) > 0
            except Exception as exc:
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise CheckpointError(
                    f"Failed to delete checkpoint for run_id={run_id!r}: {exc}"
                ) from exc

    def _close_sync(self) -> None:
        with self._db_lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    async def save(self, checkpoint: InterruptedRunState) -> None:
        async with self._async_lock:
            await asyncio.to_thread(self._save_hitl_sync, checkpoint)

    async def load(self, run_id: str) -> InterruptedRunState | None:
        async with self._async_lock:
            return await asyncio.to_thread(self._load_hitl_sync, run_id)

    async def save_state(self, state: AgentState) -> None:
        async with self._async_lock:
            await asyncio.to_thread(self._save_state_sync, state)

    async def load_state(self, run_id: str) -> AgentState | None:
        async with self._async_lock:
            return await asyncio.to_thread(self._load_state_sync, run_id)

    async def delete(self, run_id: str) -> bool:
        async with self._async_lock:
            return await asyncio.to_thread(self._delete_sync, run_id)

    def _list_rows_sync(
        self,
        table: str,
        *,
        status: CheckpointStatus | None,
        limit: int | None,
        offset: int,
    ) -> list[tuple[str, str]]:
        with self._db_lock:
            self._ensure_open()
            clauses: list[str] = []
            params: list[Any] = []
            if status is not None:
                clauses.append("status = ?")
                params.append(status)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            sql = (
                f"SELECT run_id, payload_json FROM {table} {where} "
                "ORDER BY updated_at DESC, run_id ASC"
            )
            if limit is not None:
                sql += " LIMIT ? OFFSET ?"
                params.extend([limit, offset])
            elif offset > 0:
                sql += " LIMIT -1 OFFSET ?"
                params.append(offset)
            try:
                return self._conn.execute(sql, params).fetchall()
            except sqlite3.Error as exc:
                raise CheckpointError(f"Failed to list rows from {table}: {exc}") from exc

    async def list_states(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CheckpointSummary]:
        """List lightweight metadata for stored AgentState checkpoints."""
        _validate_pagination(limit, offset)
        async with self._async_lock:
            rows = await asyncio.to_thread(
                self._list_rows_sync,
                "agent_state_checkpoints",
                status=status,
                limit=limit,
                offset=offset,
            )
        summaries: list[CheckpointSummary] = []
        for run_id, raw in rows:
            try:
                state = AgentState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize AgentState for run_id={run_id!r}: {exc}"
                ) from exc
            summaries.append(_summarize_agent_state(state))
        return summaries

    async def list_checkpoints(
        self,
        *,
        status: CheckpointStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CheckpointSummary]:
        """List lightweight metadata for stored HITL InterruptedRunState checkpoints."""
        _validate_pagination(limit, offset)
        async with self._async_lock:
            rows = await asyncio.to_thread(
                self._list_rows_sync,
                "hitl_checkpoints",
                status=status,
                limit=limit,
                offset=offset,
            )
        summaries: list[CheckpointSummary] = []
        for run_id, raw in rows:
            try:
                cp = InterruptedRunState.model_validate_json(raw)
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(
                    f"Failed to deserialize checkpoint for run_id={run_id!r}: {exc}"
                ) from exc
            summaries.append(_summarize_hitl(cp))
        return summaries

    async def list_abandoned_runs(
        self,
        *,
        stale_after_seconds: float = 300.0,
        now: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[RunRecoveryInfo]:
        """Inspect potentially abandoned 'running' or 'resuming' AgentState runs."""
        _validate_stale_after(stale_after_seconds)
        _validate_pagination(limit, offset)
        async with self._async_lock:
            rows = await asyncio.to_thread(
                self._list_rows_sync,
                "agent_state_checkpoints",
                status=None,
                limit=None,
                offset=0,
            )
        states = [
            AgentState.model_validate_json(raw)
            for _, raw in rows
        ]
        return _filter_and_paginate_abandoned(
            states,
            stale_after_seconds=stale_after_seconds,
            now=now,
            limit=limit,
            offset=offset,
        )

    async def close(self) -> None:
        """Close the underlying SQLite connection (idempotent)."""
        async with self._async_lock:
            await asyncio.to_thread(self._close_sync)

    def _delete_run_sync(
        self,
        run_id: str,
        *,
        force: bool,
        include_hitl: bool,
    ) -> bool:
        with self._db_lock:
            self._ensure_open()
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE;")
                state_row = cur.execute(
                    "SELECT status FROM agent_state_checkpoints WHERE run_id = ?;",
                    (run_id,),
                ).fetchone()
                hitl_row = (
                    cur.execute(
                        "SELECT status FROM hitl_checkpoints WHERE run_id = ?;",
                        (run_id,),
                    ).fetchone()
                    if include_hitl
                    else None
                )
                if state_row is None and hitl_row is None:
                    cur.execute("COMMIT;")
                    return False
                if state_row is not None:
                    _ensure_deletable_status(run_id, state_row[0], force=force)
                if hitl_row is not None:
                    _ensure_deletable_status(run_id, hitl_row[0], force=force)
                c1 = cur.execute(
                    "DELETE FROM agent_state_checkpoints WHERE run_id = ?;",
                    (run_id,),
                ).rowcount
                c2 = (
                    cur.execute(
                        "DELETE FROM hitl_checkpoints WHERE run_id = ?;",
                        (run_id,),
                    ).rowcount
                    if include_hitl
                    else 0
                )
                cur.execute("COMMIT;")
                return (c1 + c2) > 0
            except CheckpointError:
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            except Exception as exc:
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise CheckpointError(
                    f"Failed to delete checkpoint for run_id={run_id!r}: {exc}"
                ) from exc

    def _delete_hitl_sync(self, run_id: str, *, force: bool) -> bool:
        with self._db_lock:
            self._ensure_open()
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE;")
                hitl_row = cur.execute(
                    "SELECT status FROM hitl_checkpoints WHERE run_id = ?;",
                    (run_id,),
                ).fetchone()
                if hitl_row is None:
                    cur.execute("COMMIT;")
                    return False
                _ensure_deletable_status(run_id, hitl_row[0], force=force)
                removed = cur.execute(
                    "DELETE FROM hitl_checkpoints WHERE run_id = ?;",
                    (run_id,),
                ).rowcount
                cur.execute("COMMIT;")
                return removed > 0
            except CheckpointError:
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            except Exception as exc:
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise CheckpointError(
                    f"Failed to delete HITL checkpoint for run_id={run_id!r}: {exc}"
                ) from exc

    def _cleanup_sync(
        self,
        target: frozenset[CheckpointStatus],
        *,
        max_age_days: float | None,
        max_terminal_checkpoints: int | None,
        now: datetime,
    ) -> CleanupResult:
        with self._db_lock:
            self._ensure_open()
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE;")
                state_entries = cur.execute(
                    "SELECT run_id, status, updated_at FROM agent_state_checkpoints;"
                ).fetchall()
                hitl_entries = cur.execute(
                    "SELECT run_id, status, updated_at FROM hitl_checkpoints;"
                ).fetchall()
                del_states, ret_states, prot_states = _select_retention_deletions(
                    state_entries,
                    target_statuses=target,
                    max_age_days=max_age_days,
                    max_terminal_checkpoints=max_terminal_checkpoints,
                    now=now,
                )
                del_hitl, ret_hitl, prot_hitl = _select_retention_deletions(
                    hitl_entries,
                    target_statuses=target,
                    max_age_days=max_age_days,
                    max_terminal_checkpoints=max_terminal_checkpoints,
                    now=now,
                )
                if del_states:
                    placeholders = ", ".join("?" for _ in del_states)
                    cur.execute(
                        f"DELETE FROM agent_state_checkpoints WHERE run_id IN ({placeholders});",
                        tuple(del_states),
                    )
                if del_hitl:
                    placeholders = ", ".join("?" for _ in del_hitl)
                    cur.execute(
                        f"DELETE FROM hitl_checkpoints WHERE run_id IN ({placeholders});",
                        tuple(del_hitl),
                    )
                cur.execute("COMMIT;")
                return CleanupResult(
                    deleted_count=len(del_states) + len(del_hitl),
                    retained_count=ret_states + ret_hitl,
                    protected_retained_count=prot_states + prot_hitl,
                    deleted_run_ids=tuple(dict.fromkeys([*del_states, *del_hitl])),
                )
            except Exception as exc:
                try:
                    cur.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise CheckpointError(f"Failed to cleanup checkpoints: {exc}") from exc

    async def delete_run(
        self,
        run_id: str,
        *,
        force: bool = False,
        include_hitl: bool = True,
    ) -> bool:
        """Atomically delete a run's AgentState (and optionally HITL checkpoint)."""
        async with self._async_lock:
            return await asyncio.to_thread(
                self._delete_run_sync,
                run_id,
                force=force,
                include_hitl=include_hitl,
            )

    async def delete_hitl_checkpoint(
        self,
        run_id: str,
        *,
        force: bool = False,
    ) -> bool:
        """Atomically delete only the HITL InterruptedRunState for run_id."""
        async with self._async_lock:
            return await asyncio.to_thread(
                self._delete_hitl_sync, run_id, force=force
            )

    async def cleanup(
        self,
        *,
        statuses: Collection[CheckpointStatus] | None = None,
        max_age_days: float | None = None,
        max_terminal_checkpoints: int | None = None,
        policy: RetentionPolicy | None = None,
        now: datetime | None = None,
        force: bool = False,
    ) -> CleanupResult:
        """Atomically delete checkpoints matching retention criteria."""
        target, eff_age, eff_max = _resolve_retention_args(
            policy=policy,
            statuses=statuses,
            max_age_days=max_age_days,
            max_terminal_checkpoints=max_terminal_checkpoints,
            force=force,
        )
        now_dt = now or datetime.now(timezone.utc)
        async with self._async_lock:
            return await asyncio.to_thread(
                self._cleanup_sync,
                target,
                max_age_days=eff_age,
                max_terminal_checkpoints=eff_max,
                now=now_dt,
            )

    async def list_abandoned_runs(
        self,
        *,
        stale_after_seconds: float = 300.0,
        now: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[RunRecoveryInfo]:
        """Inspect potentially abandoned 'running' or 'resuming' AgentState runs."""
        _validate_stale_after(stale_after_seconds)
        _validate_pagination(limit, offset)
        async with self._async_lock:
            rows = await asyncio.to_thread(
                self._list_rows_sync,
                "agent_state_checkpoints",
                status=None,
                limit=None,
                offset=0,
            )
        states = [
            AgentState.model_validate_json(raw)
            for _, raw in rows
        ]
        return _filter_and_paginate_abandoned(
            states,
            stale_after_seconds=stale_after_seconds,
            now=now,
            limit=limit,
            offset=offset,
        )

    async def __aenter__(self) -> SQLiteCheckpointStore:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()
