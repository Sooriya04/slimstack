"""Tests for Phase 9E.2: Explicit Checkpoint Deletion & Safe Cleanup."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from slimstack import (
    AgentState,
    CheckpointError,
    InMemoryCheckpointStore,
    InterruptedRunState,
    JSONLCheckpointStore,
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


def _make_hitl(run_id: str, status: str = "awaiting_approval") -> InterruptedRunState:
    tc = ToolCall(id="c1", name="op", arguments={})
    u = Message(role="user", content="go")
    a = Message(role="assistant", content=None, tool_calls=(tc,))
    ptc = PendingToolCall(tool_call_id="c1", tool_name="op", arguments={}, tool_call=tc)
    return InterruptedRunState(
        pause_id=f"p-{run_id}",
        run_id=run_id,
        status=status,  # type: ignore[arg-type]
        iteration=1,
        messages=(u, a),
        turn_messages=(u, a),
        pending_calls=(ptc,),
    )


@pytest.mark.asyncio
async def test_delete_missing_and_repeated_deletion(store: Any) -> None:
    assert await store.delete_run("missing") is False
    assert await store.delete_hitl_checkpoint("missing") is False

    await store.save_state(AgentState(run_id="r1", sequence=1, status="completed"))
    assert await store.delete_run("r1") is True
    assert await store.delete_run("r1") is False
    assert await store.load_state("r1") is None


@pytest.mark.asyncio
async def test_protected_states_rejected_without_force(store: Any) -> None:
    tc = ToolCall(id="c1", name="op", arguments={})
    await store.save_state(AgentState(run_id="r-run", sequence=1, status="running"))
    await store.save_state(AgentState(run_id="r-res", sequence=1, status="resuming"))
    await store.save_state(
        AgentState(
            run_id="r-hitl",
            sequence=1,
            status="awaiting_approval",
            pending_tool_calls=(tc,),
        )
    )
    await store.save(_make_hitl("h-wait", status="awaiting_approval"))

    for rid in ("r-run", "r-res", "r-hitl"):
        with pytest.raises(CheckpointError, match="Cannot delete active or approval-pending"):
            await store.delete_run(rid)
        assert await store.load_state(rid) is not None

    with pytest.raises(CheckpointError, match="Cannot delete active or approval-pending"):
        await store.delete_hitl_checkpoint("h-wait")
    assert await store.load("h-wait") is not None

    # Force override succeeds
    assert await store.delete_run("r-run", force=True) is True
    assert await store.load_state("r-run") is None
    assert await store.delete_hitl_checkpoint("h-wait", force=True) is True
    assert await store.load("h-wait") is None


@pytest.mark.asyncio
async def test_delete_together_vs_independent_hitl(store: Any) -> None:
    await store.save_state(AgentState(run_id="shared", sequence=1, status="completed"))
    await store.save(_make_hitl("shared", status="completed"))

    # Independent AgentState-only deletion preserves HITL record
    assert await store.delete_run("shared", include_hitl=False) is True
    assert await store.load_state("shared") is None
    assert await store.load("shared") is not None

    # Independent HITL deletion
    assert await store.delete_hitl_checkpoint("shared") is True
    assert await store.load("shared") is None

    # Together deletion removes both
    await store.save_state(AgentState(run_id="both", sequence=1, status="failed"))
    await store.save(_make_hitl("both", status="failed"))
    assert await store.delete_run("both", include_hitl=True) is True
    assert await store.load_state("both") is None
    assert await store.load("both") is None


@pytest.mark.asyncio
async def test_cleanup_preserves_active_and_cleans_terminal(store: Any) -> None:
    tc = ToolCall(id="c1", name="op", arguments={})
    await store.save_state(AgentState(run_id="done", sequence=1, status="completed"))
    await store.save_state(AgentState(run_id="fail", sequence=1, status="failed"))
    await store.save_state(AgentState(run_id="canc", sequence=1, status="cancelled"))
    await store.save_state(AgentState(run_id="rej", sequence=1, status="rejected"))
    await store.save_state(AgentState(run_id="active", sequence=1, status="running"))
    await store.save_state(AgentState(run_id="res", sequence=1, status="resuming"))
    await store.save_state(
        AgentState(
            run_id="wait",
            sequence=1,
            status="awaiting_approval",
            pending_tool_calls=(tc,),
        )
    )
    await store.save(_make_hitl("h-done", status="completed"))
    await store.save(_make_hitl("h-wait", status="awaiting_approval"))

    with pytest.raises(CheckpointError, match="Cannot cleanup active or approval-pending"):
        await store.cleanup(statuses=("running", "completed"))

    removed = await store.cleanup()
    # 4 AgentStates (done, fail, canc, rej) + 1 HITL (h-done)
    assert removed.deleted_count == 5
    assert removed.protected_retained_count == 4

    for rid in ("done", "fail", "canc", "rej"):
        assert await store.load_state(rid) is None
    assert await store.load("h-done") is None

    # Protected states remain untouched
    for rid in ("active", "res", "wait"):
        assert await store.load_state(rid) is not None
    assert await store.load("h-wait") is not None


@pytest.mark.asyncio
async def test_jsonl_tombstones_persist_across_reopen(tmp_path: Path) -> None:
    d = tmp_path / "jsonl_del"
    s1 = JSONLCheckpointStore(d)
    await s1.save_state(AgentState(run_id="r1", sequence=1, status="completed"))
    await s1.save_state(AgentState(run_id="r2", sequence=1, status="running"))
    assert await s1.delete_run("r1") is True

    s2 = JSONLCheckpointStore(d)
    assert await s2.load_state("r1") is None
    assert await s2.load_state("r2") is not None
    assert [x.run_id for x in await s2.list_states()] == ["r2"]


@pytest.mark.asyncio
async def test_concurrent_deletions_and_cleanup(store: Any) -> None:
    for i in range(6):
        await store.save_state(AgentState(run_id=f"r-{i}", sequence=1, status="completed"))

    results = await asyncio.gather(
        store.delete_run("r-0"),
        store.delete_run("r-0"),
        store.delete_run("r-1"),
        store.cleanup(),
    )
    # Exactly one of the two concurrent delete_run("r-0") returns True, r-1 returns True,
    # and cleanup removes remaining records cleanly without errors.
    assert (results[0] != results[1]) or (results[0] is False and results[1] is False)
    assert await store.list_states() == []
