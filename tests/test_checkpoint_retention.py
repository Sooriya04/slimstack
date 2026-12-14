"""Tests for Phase 9E.3: Checkpoint Retention Policies across all backends."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from pydantic import ValidationError

from slimstack import (
    AgentState,
    CheckpointError,
    CleanupResult,
    InMemoryCheckpointStore,
    InterruptedRunState,
    JSONLCheckpointStore,
    RetentionPolicy,
    SQLiteCheckpointStore,
)
from slimstack.hitl import PendingToolCall
from slimstack.types.messages import Message, ToolCall


@pytest_asyncio.fixture(params=["memory", "jsonl", "sqlite"])
async def store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    kind = request.param
    if kind == "memory":
        yield InMemoryCheckpointStore()
    elif kind == "jsonl":
        yield JSONLCheckpointStore(tmp_path / "jsonl")
    else:
        async with SQLiteCheckpointStore(tmp_path / "cp.db") as s:
            yield s


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def test_retention_policy_validation() -> None:
    p = RetentionPolicy(max_age_days=30, max_terminal_checkpoints=100)
    assert p.max_age_days == 30.0
    assert p.max_terminal_checkpoints == 100

    with pytest.raises(ValidationError):
        RetentionPolicy(max_age_days=-1)
    with pytest.raises(ValidationError):
        RetentionPolicy(max_terminal_checkpoints=-1)
    with pytest.raises(ValidationError):
        RetentionPolicy(max_age_days=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RetentionPolicy(max_terminal_checkpoints=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="protected statuses"):
        RetentionPolicy(statuses=("running", "completed"))


@pytest.mark.asyncio
async def test_retention_age_boundaries_and_protected_states(store: Any) -> None:
    now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = _iso(now - timedelta(days=31))
    exact_ts = _iso(now - timedelta(days=30))
    fresh_ts = _iso(now - timedelta(days=29, hours=23))

    tc = ToolCall(id="c1", name="op", arguments={})
    await store.save_state(
        AgentState(run_id="old-done", sequence=1, status="completed", updated_at=old_ts)
    )
    await store.save_state(
        AgentState(run_id="exact-fail", sequence=1, status="failed", updated_at=exact_ts)
    )
    await store.save_state(
        AgentState(run_id="fresh-canc", sequence=1, status="cancelled", updated_at=fresh_ts)
    )
    # Protected states even when very old
    await store.save_state(
        AgentState(run_id="old-run", sequence=1, status="running", updated_at=old_ts)
    )
    await store.save_state(
        AgentState(run_id="old-res", sequence=1, status="resuming", updated_at=old_ts)
    )
    await store.save_state(
        AgentState(
            run_id="old-wait",
            sequence=1,
            status="awaiting_approval",
            pending_tool_calls=(tc,),
            updated_at=old_ts,
        )
    )

    res = await store.cleanup(max_age_days=30, now=now)
    assert isinstance(res, CleanupResult)
    assert res.deleted_count == 2
    assert set(res.deleted_run_ids) == {"old-done", "exact-fail"}
    assert res.retained_count == 4
    assert res.protected_retained_count == 3

    assert await store.load_state("old-done") is None
    assert await store.load_state("exact-fail") is None
    assert await store.load_state("fresh-canc") is not None
    assert await store.load_state("old-run") is not None
    assert await store.load_state("old-res") is not None
    assert await store.load_state("old-wait") is not None


@pytest.mark.asyncio
async def test_retention_max_terminal_count_and_combined_rules(store: Any) -> None:
    now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    for i in range(5):
        await store.save_state(
            AgentState(
                run_id=f"c-{i}",
                sequence=1,
                status="completed",
                updated_at=_iso(now - timedelta(days=i)),
            )
        )
    # Protected state must not count toward terminal limit or be deleted
    await store.save_state(
        AgentState(
            run_id="active",
            sequence=1,
            status="running",
            updated_at=_iso(now - timedelta(days=100)),
        )
    )

    # Combined: max_age_days=3 deletes c-3 (3d) and c-4 (4d);
    # remaining terminal: c-0, c-1, c-2; max_terminal_checkpoints=2 deletes c-2.
    res = await store.cleanup(
        max_age_days=3,
        max_terminal_checkpoints=2,
        now=now,
    )
    assert res.deleted_count == 3
    assert set(res.deleted_run_ids) == {"c-2", "c-3", "c-4"}
    assert res.retained_count == 3  # c-0, c-1, active
    assert res.protected_retained_count == 1

    assert await store.load_state("c-0") is not None
    assert await store.load_state("c-1") is not None
    assert await store.load_state("active") is not None


@pytest.mark.asyncio
async def test_retention_policy_object_and_hitl_records(store: Any) -> None:
    now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    tc = ToolCall(id="c1", name="op", arguments={})
    u = Message(role="user", content="go")
    a = Message(role="assistant", content=None, tool_calls=(tc,))
    ptc = PendingToolCall(tool_call_id="c1", tool_name="op", arguments={}, tool_call=tc)

    await store.save(
        InterruptedRunState(
            pause_id="p1",
            run_id="h-old-done",
            status="completed",
            iteration=1,
            messages=(u, a),
            turn_messages=(u, a),
            pending_calls=(ptc,),
            updated_at=_iso(now - timedelta(days=10)),
        )
    )
    await store.save(
        InterruptedRunState(
            pause_id="p2",
            run_id="h-old-wait",
            status="awaiting_approval",
            iteration=1,
            messages=(u, a),
            turn_messages=(u, a),
            pending_calls=(ptc,),
            updated_at=_iso(now - timedelta(days=10)),
        )
    )

    policy = RetentionPolicy(max_age_days=5, max_terminal_checkpoints=0)
    res = await store.cleanup(policy=policy, now=now)
    assert res.deleted_count == 1
    assert res.deleted_run_ids == ("h-old-done",)
    assert res.protected_retained_count == 1
    assert await store.load("h-old-wait") is not None


@pytest.mark.asyncio
async def test_retention_concurrent_updates_safe(store: Any) -> None:
    now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = _iso(now - timedelta(days=40))
    for i in range(5):
        await store.save_state(
            AgentState(run_id=f"r-{i}", sequence=1, status="completed", updated_at=old_ts)
        )

    async def writer() -> None:
        await store.save_state(
            AgentState(run_id="fresh", sequence=1, status="running", updated_at=_iso(now))
        )

    res, _ = await asyncio.gather(
        store.cleanup(max_age_days=30, now=now),
        writer(),
    )
    assert res.deleted_count == 5
    assert await store.load_state("fresh") is not None

    with pytest.raises(CheckpointError, match="Cannot cleanup active or approval-pending"):
        await store.cleanup(statuses=("running",))


@pytest.mark.asyncio
async def test_corrupted_state_raises_checkpoint_error_in_cleanup_and_abandoned() -> None:
    store = InMemoryCheckpointStore()
    store._states["bad"] = "{not-valid-json"
    with pytest.raises(CheckpointError, match="Failed to deserialize AgentState"):
        await store.cleanup()
    with pytest.raises(CheckpointError, match="Failed to deserialize AgentState"):
        await store.list_abandoned_runs()
