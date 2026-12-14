"""Tests for JSONLCheckpointStore (Phase 9D)."""

from __future__ import annotations

import asyncio
import json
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
    Model,
    tool,
)
from slimstack.checkpoints import JSONLCheckpointStore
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


def test_public_default_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    store = JSONLCheckpointStore()
    assert store.directory == Path("./checkpoints")
    assert (tmp_path / "checkpoints").is_dir()


@pytest.mark.asyncio
async def test_jsonl_directory_creation_and_round_trips(tmp_path: Path) -> None:
    target_dir = tmp_path / "nested" / "checkpoints"
    store = JSONLCheckpointStore(target_dir)
    assert target_dir.is_dir()
    assert isinstance(store, CheckpointStore)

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
    await store.save_state(state)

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
    await store.save(hitl)

    assert (target_dir / "agent_states.jsonl").exists()
    assert (target_dir / "hitl_states.jsonl").exists()

    # Re-open in a fresh store instance
    store2 = JSONLCheckpointStore(target_dir)
    assert await store2.load_state("run-1") == state
    assert await store2.load("hitl-1") == hitl
    assert await store2.load_state("missing") is None
    assert await store2.load("missing") is None


@pytest.mark.asyncio
async def test_jsonl_multiple_runs_sequence_transitions_and_delete(tmp_path: Path) -> None:
    store = JSONLCheckpointStore(tmp_path)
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

    # Verify deletion persists across new store instance while r2 remains
    store2 = JSONLCheckpointStore(tmp_path)
    assert await store2.load_state("r1") is None
    r2 = await store2.load_state("r2")
    assert r2 is not None and r2.run_id == "r2"


@pytest.mark.asyncio
async def test_jsonl_incomplete_tail_and_corrupted_records(tmp_path: Path) -> None:
    store = JSONLCheckpointStore(tmp_path)
    s1 = AgentState(run_id="r1", sequence=1, status="running", iteration=1)
    await store.save_state(s1)

    # Append an incomplete trailing line (no newline) simulating mid-write crash
    agent_file = tmp_path / "agent_states.jsonl"
    with agent_file.open("ab") as f:
        f.write(b'{"run_id": "r1", "sequence": 2, "status": "comp')

    store2 = JSONLCheckpointStore(tmp_path)
    assert await store2.load_state("r1") == s1

    # Now write a complete corrupted JSON line (with trailing newline)
    with agent_file.open("wb") as f:
        f.write(b"{not valid json\n")

    store3 = JSONLCheckpointStore(tmp_path)
    with pytest.raises(CheckpointError, match="Corrupted JSONL record"):
        await store3.load_state("r1")


@pytest.mark.asyncio
async def test_jsonl_concurrent_writes_and_concurrent_resume(tmp_path: Path) -> None:
    store = JSONLCheckpointStore(tmp_path)

    async def write_seq(run_id: str) -> None:
        for seq in range(1, 6):
            await store.save_state(
                AgentState(run_id=run_id, sequence=seq, status="running", iteration=seq)
            )

    await asyncio.gather(write_seq("a"), write_seq("b"))
    assert (await store.load_state("a")).sequence == 5  # type: ignore[union-attr]
    assert (await store.load_state("b")).sequence == 5  # type: ignore[union-attr]

    # Concurrent resume attempts
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    @tool
    async def slow_tool() -> str:
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return "ok"

    tc = ToolCall(id="c1", name="slow_tool", arguments={})
    u = Message(role="user", content="go")
    a = Message(role="assistant", content=None, tool_calls=(tc,))
    await store.save_state(
        AgentState(
            run_id="conc",
            sequence=1,
            status="failed",
            iteration=1,
            messages=(u, a),
            turn_messages=(u, a),
            pending_tool_calls=(tc,),
        )
    )

    agent = Agent(
        model=_mock_model([_json_response(_text_payload("done"))]),
        tools=[slow_tool],
        checkpoint_store=store,
    )
    t1 = asyncio.create_task(agent.resume_run("conc"))
    await entered.wait()
    t2 = asyncio.create_task(agent.resume_run("conc"))
    release.set()
    r1, r2 = await asyncio.gather(t1, t2, return_exceptions=True)
    assert not isinstance(r1, Exception)
    assert isinstance(r2, CheckpointError)
    assert calls == 1


@pytest.mark.asyncio
async def test_jsonl_agent_resume_and_hitl_across_restart(tmp_path: Path) -> None:
    @tool
    def add(a: int, b: int) -> int:
        return a + b

    store1 = JSONLCheckpointStore(tmp_path / "runs")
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

    # Find run_id from file
    lines = (tmp_path / "runs" / "agent_states.jsonl").read_text().splitlines()
    run_id = json.loads(lines[-1])["run_id"]

    # New store instance + new Agent resumes and finishes
    store2 = JSONLCheckpointStore(tmp_path / "runs")
    agent2 = Agent(
        model=_mock_model([_json_response(_text_payload("5"))]),
        tools=[add],
        checkpoint_store=store2,
    )
    res = await agent2.resume_run(run_id)
    assert res.response.message.content == "5"

    # HITL compatibility across restart
    @tool(requires_approval=True)
    def deploy(env: str) -> str:
        return f"deployed:{env}"

    store_h1 = JSONLCheckpointStore(tmp_path / "hitl")
    agent_h1 = Agent(
        model=_mock_model([_json_response(_tool_payload([("c1", "deploy", {"env": "prod"})]))]),
        tools=[deploy],
        checkpoint_store=store_h1,
    )
    paused = await agent_h1.run("deploy prod")
    assert paused.termination_reason == "awaiting_approval"
    assert paused.pending_state is not None

    store_h2 = JSONLCheckpointStore(tmp_path / "hitl")
    agent_h2 = Agent(
        model=_mock_model([_json_response(_text_payload("shipped"))]),
        tools=[deploy],
        checkpoint_store=store_h2,
    )
    resumed = await agent_h2.resume_from_checkpoint(
        paused.pending_state.run_id,
        [ApprovalResponse(tool_call_id="c1", decision="approve")],
    )
    assert resumed.response.message.content == "shipped"


@pytest.mark.asyncio
async def test_jsonl_compact_reclaims_obsolete_and_preserves_live(tmp_path: Path) -> None:
    d = tmp_path / "compact"
    store = JSONLCheckpointStore(d)
    for seq in range(1, 5):
        await store.save_state(
            AgentState(run_id="r1", sequence=seq, status="running", iteration=seq)
        )
    await store.save_state(AgentState(run_id="r2", sequence=1, status="completed"))
    await store.delete_run("r2")

    agent_file = d / "agent_states.jsonl"
    assert len(agent_file.read_text().splitlines()) == 6  # 4 for r1 + 1 for r2 + 1 tombstone

    reclaimed = await store.compact()
    assert reclaimed == 5
    lines = agent_file.read_text().splitlines()
    assert len(lines) == 1

    # Verify offsets and persistence after compaction and re-open
    s1 = await store.load_state("r1")
    assert s1 is not None and s1.sequence == 4
    assert await store.load_state("r2") is None

    store2 = JSONLCheckpointStore(d)
    s1_reopened = await store2.load_state("r1")
    assert s1_reopened is not None and s1_reopened.sequence == 4
    await store2.save_state(AgentState(run_id="r1", sequence=5, status="completed"))
    assert (await store2.load_state("r1")).sequence == 5  # type: ignore[union-attr]
