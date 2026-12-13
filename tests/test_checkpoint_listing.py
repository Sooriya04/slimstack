"""Tests for Phase 9E.1: Checkpoint Listing & Inspection across all backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from slimstack import (
    AgentState,
    CheckpointSummary,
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


@pytest.mark.asyncio
async def test_listing_empty_store(store: Any) -> None:
    assert await store.list_states() == []
    assert await store.list_checkpoints() == []


@pytest.mark.asyncio
async def test_list_states_ordering_filtering_and_pagination(store: Any) -> None:
    tc = ToolCall(id="c1", name="echo", arguments={"x": "1"})
    u = Message(role="user", content="hi")
    a = Message(role="assistant", content=None, tool_calls=(tc,))

    s1 = AgentState(
        run_id="run-b",
        sequence=1,
        status="completed",
        iteration=2,
        messages=(u, a),
        tool_executions=1,
        created_at="2026-01-01T00:00:01+00:00",
        updated_at="2026-01-01T00:00:10+00:00",
    )
    s2 = AgentState(
        run_id="run-a",
        sequence=2,
        status="failed",
        iteration=1,
        messages=(u,),
        pending_tool_calls=(tc,),
        created_at="2026-01-01T00:00:02+00:00",
        updated_at="2026-01-01T00:00:10+00:00",
    )
    s3 = AgentState(
        run_id="run-c",
        sequence=3,
        status="completed",
        iteration=3,
        messages=(u, a, u),
        tool_executions=2,
        created_at="2026-01-01T00:00:03+00:00",
        updated_at="2026-01-01T00:00:20+00:00",
    )

    for s in (s1, s2, s3):
        await store.save_state(s)

    all_items = await store.list_states()
    assert all(isinstance(item, CheckpointSummary) for item in all_items)
    # Ordered by updated_at DESC, tie-broken by run_id ASC: run-c (20s), run-a (10s), run-b (10s)
    assert [item.run_id for item in all_items] == ["run-c", "run-a", "run-b"]

    # Metadata check (lightweight summary without full messages)
    c_item = all_items[0]
    assert c_item.sequence == 3
    assert c_item.message_count == 3
    assert c_item.pending_tool_count == 0
    assert c_item.tool_executions == 2
    assert c_item.pause_id is None
    assert not hasattr(c_item, "messages")

    a_item = all_items[1]
    assert a_item.pending_tool_count == 1

    # Status filtering
    completed = await store.list_states(status="completed")
    assert [item.run_id for item in completed] == ["run-c", "run-b"]
    failed = await store.list_states(status="failed")
    assert [item.run_id for item in failed] == ["run-a"]
    cancelled = await store.list_states(status="cancelled")
    assert cancelled == []

    # Pagination
    assert [item.run_id for item in await store.list_states(limit=2)] == ["run-c", "run-a"]
    assert [item.run_id for item in await store.list_states(limit=2, offset=1)] == [
        "run-a",
        "run-b",
    ]
    assert [item.run_id for item in await store.list_states(offset=2)] == ["run-b"]
    assert await store.list_states(limit=0) == []

    # Deletion removes from listing
    await store.delete("run-a")
    assert [item.run_id for item in await store.list_states()] == ["run-c", "run-b"]


@pytest.mark.asyncio
async def test_list_checkpoints_hitl_filtering_and_ordering(store: Any) -> None:
    tc = ToolCall(id="c1", name="deploy", arguments={"env": "prod"})
    u = Message(role="user", content="deploy")
    a = Message(role="assistant", content=None, tool_calls=(tc,))
    ptc = PendingToolCall(
        tool_call_id="c1", tool_name="deploy", arguments={"env": "prod"}, tool_call=tc
    )

    h1 = InterruptedRunState(
        pause_id="p1",
        run_id="hitl-1",
        status="awaiting_approval",
        iteration=1,
        messages=(u, a),
        turn_messages=(u, a),
        pending_calls=(ptc,),
        created_at="2026-01-01T00:00:01+00:00",
        updated_at="2026-01-01T00:00:05+00:00",
    )
    h2 = InterruptedRunState(
        pause_id="p2",
        run_id="hitl-2",
        status="completed",
        iteration=2,
        messages=(u, a),
        turn_messages=(u, a),
        pending_calls=(ptc,),
        created_at="2026-01-01T00:00:02+00:00",
        updated_at="2026-01-01T00:00:15+00:00",
    )
    await store.save(h1)
    await store.save(h2)

    items = await store.list_checkpoints()
    assert [i.run_id for i in items] == ["hitl-2", "hitl-1"]
    assert items[0].pause_id == "p2"
    assert items[1].pause_id == "p1"
    assert items[1].pending_tool_count == 1

    waiting = await store.list_checkpoints(status="awaiting_approval")
    assert [i.run_id for i in waiting] == ["hitl-1"]

    paged = await store.list_checkpoints(limit=1, offset=1)
    assert [i.run_id for i in paged] == ["hitl-1"]


@pytest.mark.asyncio
async def test_list_invalid_pagination_raises(store: Any) -> None:
    with pytest.raises(ValueError):
        await store.list_states(limit=-1)
    with pytest.raises(ValueError):
        await store.list_states(offset=-1)
    with pytest.raises(ValueError):
        await store.list_checkpoints(limit=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await store.list_checkpoints(offset=True)  # type: ignore[arg-type]
