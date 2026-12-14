"""Tests for SQLiteCheckpointStore (Phase 9D)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest

from slimstack import (
    Agent,
    AgentState,
    ApprovalResponse,
    CheckpointError,
    CheckpointStore,
    InterruptedRunState,
    JSONLCheckpointStore,
    Model,
    SQLiteCheckpointStore,
    tool,
)
from slimstack.hitl import PendingToolCall
from slimstack.types.messages import Message, ToolCall


def _json_response(payload: dict[str, Any], status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


def _text_payload(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _tool_payload(calls: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        "id": "chatcmpl-tc",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for cid, name, args in calls
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
    }


def _mock_model(responses: list[httpx.Response]) -> Model:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    return Model(
        model_name="gpt-4o-mini",
        api_key="test-key",
        base_url="https://api.example.com/v1",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def test_public_exports() -> None:
    assert JSONLCheckpointStore is not None
    assert SQLiteCheckpointStore is not None


@pytest.mark.asyncio
async def test_sqlite_default_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    async with SQLiteCheckpointStore() as store:
        assert store.path == Path("./checkpoints.db")
        assert (tmp_path / "checkpoints.db").exists()


@pytest.mark.asyncio
async def test_sqlite_directory_creation_round_trips_and_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "data" / "checkpoints.db"
    tc = ToolCall(id="c1", name="echo", arguments={"msg": "hi"})
    u = Message(role="user", content="hello")
    a = Message(role="assistant", content=None, tool_calls=(tc,))
    state = AgentState(
        run_id="run-1",
        sequence=1,
        status="running",
        iteration=1,
        messages=(u, a),
        turn_messages=(u, a),
        pending_tool_calls=(tc,),
        tool_executions=0,
    )
    hitl = InterruptedRunState(
        pause_id="p1",
        run_id="hitl-1",
        status="awaiting_approval",
        iteration=1,
        messages=(u, a),
        turn_messages=(u, a),
        pending_calls=(
            PendingToolCall(
                tool_call_id="c1",
                tool_name="echo",
                arguments={"msg": "hi"},
                tool_call=tc,
            ),
        ),
    )

    async with SQLiteCheckpointStore(db_path) as store:
        assert db_path.parent.is_dir()
        assert isinstance(store, CheckpointStore)
        await store.save_state(state)
        await store.save(hitl)

    async with SQLiteCheckpointStore(db_path) as store2:
        assert await store2.load_state("run-1") == state
        assert await store2.load("hitl-1") == hitl
        assert await store2.load_state("missing") is None
        assert await store2.load("missing") is None


@pytest.mark.asyncio
async def test_sqlite_sequence_transitions_delete_and_multiple_runs(tmp_path: Path) -> None:
    db_path = tmp_path / "cp.db"
    async with SQLiteCheckpointStore(db_path) as store:
        await store.save_state(AgentState(run_id="r1", sequence=1, status="running"))
        await store.save_state(AgentState(run_id="r2", sequence=1, status="running"))
        await store.save_state(AgentState(run_id="r1", sequence=2, status="completed"))

        with pytest.raises(CheckpointError, match="Stale checkpoint sequence"):
            await store.save_state(AgentState(run_id="r1", sequence=2, status="running"))

        tc = ToolCall(id="c1", name="op", arguments={})
        with pytest.raises(CheckpointError, match="Invalid AgentState transition"):
            await store.save_state(
                AgentState(
                    run_id="r1",
                    sequence=3,
                    status="awaiting_approval",
                    pending_tool_calls=(tc,),
                )
            )

        assert await store.delete("r1") is True
        assert await store.delete("r1") is False

    async with SQLiteCheckpointStore(db_path) as store2:
        assert await store2.load_state("r1") is None
        r2 = await store2.load_state("r2")
        assert r2 is not None and r2.run_id == "r2"


@pytest.mark.asyncio
async def test_sqlite_corrupted_payload_and_unsupported_version(tmp_path: Path) -> None:
    db_path = tmp_path / "corrupt.db"
    async with SQLiteCheckpointStore(db_path) as store:
        await store.save_state(AgentState(run_id="r1", sequence=1, status="running"))

    # Corrupt payload directly in SQLite
    conn = sqlite3.connect(db_path)
    conn.execute(
        "UPDATE agent_state_checkpoints SET payload_json = ? WHERE run_id = ?;",
        ("{corrupted-json", "r1"),
    )
    conn.execute(
        """
        INSERT INTO agent_state_checkpoints (
            run_id, checkpoint_version, sequence, status, payload_json, created_at, updated_at
        ) VALUES ('r-ver', 999, 1, 'running', ?, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
        """,
        (json.dumps({**AgentState(run_id="r-ver", sequence=1).model_dump(), "checkpoint_version": 999}),),
    )
    conn.commit()
    conn.close()

    async with SQLiteCheckpointStore(db_path) as store2:
        with pytest.raises(CheckpointError, match="Failed to deserialize AgentState"):
            await store2.load_state("r1")
        with pytest.raises(CheckpointError, match="Failed to deserialize AgentState"):
            await store2.save_state(AgentState(run_id="r1", sequence=2, status="running"))
        with pytest.raises(CheckpointError, match="Unsupported checkpoint_version"):
            await store2.load_state("r-ver")


@pytest.mark.asyncio
async def test_sqlite_concurrent_writes_and_cross_instance_resume(tmp_path: Path) -> None:
    db_path = tmp_path / "conc.db"
    async with SQLiteCheckpointStore(db_path) as store:
        async def write_seq(run_id: str) -> None:
            for seq in range(1, 6):
                await store.save_state(
                    AgentState(run_id=run_id, sequence=seq, status="running", iteration=seq)
                )

        await asyncio.gather(write_seq("a"), write_seq("b"))
        assert (await store.load_state("a")).sequence == 5  # type: ignore[union-attr]
        assert (await store.load_state("b")).sequence == 5  # type: ignore[union-attr]

    # Cross-instance concurrent resume on the same SQLite file
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    @tool
    async def slow_step() -> str:
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return "ok"

    tc = ToolCall(id="c1", name="slow_step", arguments={})
    u = Message(role="user", content="go")
    a = Message(role="assistant", content=None, tool_calls=(tc,))
    async with SQLiteCheckpointStore(db_path) as init_store:
        await init_store.save_state(
            AgentState(
                run_id="cross-run",
                sequence=1,
                status="failed",
                iteration=1,
                messages=(u, a),
                turn_messages=(u, a),
                pending_tool_calls=(tc,),
            )
        )

    async with SQLiteCheckpointStore(db_path) as s1, SQLiteCheckpointStore(db_path) as s2:
        a1 = Agent(
            model=_mock_model([_json_response(_text_payload("done1"))]),
            tools=[slow_step],
            checkpoint_store=s1,
        )
        a2 = Agent(
            model=_mock_model([_json_response(_text_payload("done2"))]),
            tools=[slow_step],
            checkpoint_store=s2,
        )
        t1 = asyncio.create_task(a1.resume_run("cross-run"))
        await entered.wait()
        t2 = asyncio.create_task(a2.resume_run("cross-run"))
        await asyncio.sleep(0.02)
        release.set()
        r1, r2 = await asyncio.gather(t1, t2, return_exceptions=True)
        assert not isinstance(r1, Exception)
        assert isinstance(r2, CheckpointError)
        assert calls == 1


@pytest.mark.asyncio
async def test_sqlite_agent_resume_hitl_and_event_loop_responsiveness(tmp_path: Path) -> None:
    db_path = tmp_path / "agent.db"

    @tool
    def add(a: int, b: int) -> int:
        return a + b

    async with SQLiteCheckpointStore(db_path) as store1:
        agent1 = Agent(
            model=_mock_model(
                [
                    _json_response(_tool_payload([("c1", "add", {"a": 2, "b": 3})])),
                    _json_response({"error": {"message": "503"}}, status=503),
                ]
            ),
            tools=[add],
            checkpoint_store=store1,
        )
        with pytest.raises(Exception):
            await agent1.run("2+3")

    conn = sqlite3.connect(db_path)
    run_id = conn.execute("SELECT run_id FROM agent_state_checkpoints LIMIT 1;").fetchone()[0]
    conn.close()

    # Event-loop responsiveness check during SQLite resume
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        for _ in range(5):
            await asyncio.sleep(0)
            ticks += 1

    async with SQLiteCheckpointStore(db_path) as store2:
        agent2 = Agent(
            model=_mock_model([_json_response(_text_payload("5"))]),
            tools=[add],
            checkpoint_store=store2,
        )
        res, _ = await asyncio.gather(agent2.resume_run(run_id), ticker())
        assert res.response.message.content == "5"
        assert ticks == 5

    # HITL compatibility across restart
    @tool(requires_approval=True)
    def deploy(env: str) -> str:
        return f"deployed:{env}"

    hitl_db = tmp_path / "hitl.db"
    async with SQLiteCheckpointStore(hitl_db) as h1:
        ah1 = Agent(
            model=_mock_model([_json_response(_tool_payload([("c1", "deploy", {"env": "prod"})]))]),
            tools=[deploy],
            checkpoint_store=h1,
        )
        paused = await ah1.run("deploy prod")
        assert paused.termination_reason == "awaiting_approval"
        assert paused.pending_state is not None

    async with SQLiteCheckpointStore(hitl_db) as h2:
        ah2 = Agent(
            model=_mock_model([_json_response(_text_payload("shipped"))]),
            tools=[deploy],
            checkpoint_store=h2,
        )
        resumed = await ah2.resume_from_checkpoint(
            paused.pending_state.run_id,
            [ApprovalResponse(tool_call_id="c1", decision="approve")],
        )
        assert resumed.response.message.content == "shipped"


@pytest.mark.asyncio
async def test_sqlite_list_abandoned_filters_in_sql_without_touching_terminal_json(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sql_filter.db"
    async with SQLiteCheckpointStore(db_path) as store:
        await store.save_state(
            AgentState(
                run_id="stale-active",
                sequence=1,
                status="running",
                updated_at="2020-01-01T00:00:00+00:00",
            )
        )
        await store.save_state(AgentState(run_id="done", sequence=1, status="completed"))

    # Corrupt the completed row's payload_json: SQL filtering must skip it completely!
    conn = sqlite3.connect(db_path)
    conn.execute(
        "UPDATE agent_state_checkpoints SET payload_json = ? WHERE run_id = ?;",
        ("{corrupted", "done"),
    )
    conn.commit()
    conn.close()

    async with SQLiteCheckpointStore(db_path) as store2:
        abandoned = await store2.list_abandoned_runs(stale_after_seconds=60)
        assert [a.run_id for a in abandoned] == ["stale-active"]
