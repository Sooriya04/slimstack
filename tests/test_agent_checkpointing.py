"""Tests for Phase 9B: Versioned AgentState Checkpointing."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from slimstack import (
    CHECKPOINT_VERSION,
    Agent,
    AgentState,
    ApprovalResponse,
    CheckpointError,
    CheckpointStore,
    InMemoryCheckpointStore,
    Model,
    tool,
)
from slimstack.types.messages import ToolCall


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


def _sse_response(chunks: list[dict[str, Any]]) -> httpx.Response:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return httpx.Response(
        200,
        content="".join(lines).encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )


def _mock_model(responses: list[httpx.Response]) -> Model:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return Model(
        model_name="gpt-4o-mini",
        api_key="test-key",
        base_url="https://api.example.com/v1",
        client=client,
    )


class RecordingStore(InMemoryCheckpointStore):
    """InMemoryCheckpointStore that records every AgentState snapshot saved."""

    def __init__(self) -> None:
        super().__init__()
        self.history: list[AgentState] = []

    async def save_state(self, state: AgentState) -> None:
        await super().save_state(state)
        self.history.append(state)


def test_agent_state_versioning_and_sequence_validation() -> None:
    s = AgentState()
    assert s.checkpoint_version == CHECKPOINT_VERSION
    assert s.sequence == 0

    s2 = AgentState(run_id="r1", sequence=3, status="running", iteration=1)
    assert s2.sequence == 3
    assert s2.checkpoint_version == CHECKPOINT_VERSION

    with pytest.raises(ValidationError, match="Unsupported checkpoint_version"):
        AgentState(checkpoint_version=99)

    with pytest.raises(ValidationError):
        AgentState(sequence=-1)

    with pytest.raises(ValidationError):
        AgentState(sequence=True)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        AgentState(checkpoint_version=True)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_store_save_load_delete_and_missing_corrupted() -> None:
    store = InMemoryCheckpointStore()
    assert isinstance(store, CheckpointStore)
    assert await store.load_state("missing") is None

    s1 = AgentState(run_id="r1", sequence=1, status="running", iteration=1)
    await store.save_state(s1)
    loaded = await store.load_state("r1")
    assert loaded == s1

    assert await store.delete("r1") is True
    assert await store.delete("r1") is False
    assert await store.load_state("r1") is None

    # Corrupted JSON
    store._states["bad"] = "{not valid json"
    with pytest.raises(CheckpointError, match="Failed to deserialize AgentState"):
        await store.load_state("bad")
    with pytest.raises(CheckpointError, match="Failed to deserialize AgentState"):
        await store.save_state(AgentState(run_id="bad", sequence=1))

    # Unsupported version in stored JSON
    raw_bad_ver = s1.model_dump()
    raw_bad_ver["checkpoint_version"] = 999
    store._states["bad-ver"] = json.dumps(raw_bad_ver)
    with pytest.raises(CheckpointError, match="Unsupported checkpoint_version"):
        await store.load_state("bad-ver")


@pytest.mark.asyncio
async def test_stale_sequence_and_state_transitions() -> None:
    store = InMemoryCheckpointStore()
    s1 = AgentState(run_id="r1", sequence=2, status="running", iteration=1)
    await store.save_state(s1)

    # Same or lower sequence rejected
    with pytest.raises(CheckpointError, match="Stale checkpoint sequence"):
        await store.save_state(AgentState(run_id="r1", sequence=2, status="running"))
    with pytest.raises(CheckpointError, match="Stale checkpoint sequence"):
        await store.save_state(AgentState(run_id="r1", sequence=1, status="completed"))

    # Valid transition: running -> completed
    s2 = AgentState(run_id="r1", sequence=3, status="completed", iteration=1)
    await store.save_state(s2)

    # Terminal -> awaiting_approval is invalid even with newer sequence
    tc = ToolCall(id="c1", name="echo", arguments={"x": "1"})
    with pytest.raises(CheckpointError, match="Invalid AgentState transition"):
        await store.save_state(
            AgentState(
                run_id="r1",
                sequence=4,
                status="awaiting_approval",
                pending_tool_calls=(tc,),
            )
        )

    # Legitimate newer transition from terminal (completed -> running) is allowed
    s4 = AgentState(run_id="r1", sequence=4, status="running", iteration=2)
    await store.save_state(s4)
    assert (await store.load_state("r1")) == s4


@pytest.mark.asyncio
async def test_concurrent_saves_isolated_and_ordered() -> None:
    store = InMemoryCheckpointStore()

    async def write_run(run_id: str) -> None:
        for seq in range(1, 6):
            await store.save_state(
                AgentState(run_id=run_id, sequence=seq, status="running", iteration=seq)
            )

    await asyncio.gather(write_run("run-a"), write_run("run-b"))
    a = await store.load_state("run-a")
    b = await store.load_state("run-b")
    assert a is not None and a.sequence == 5
    assert b is not None and b.sequence == 5

    # Concurrent conflicting writes on same run_id with same sequence: one succeeds, one fails
    results = await asyncio.gather(
        store.save_state(AgentState(run_id="run-a", sequence=6, status="running")),
        store.save_state(AgentState(run_id="run-a", sequence=6, status="completed")),
        return_exceptions=True,
    )
    errors = [r for r in results if isinstance(r, Exception)]
    assert len(errors) == 1
    assert isinstance(errors[0], CheckpointError)


@pytest.mark.asyncio
async def test_agent_run_checkpoint_boundaries_and_no_tool_exec_on_load() -> None:
    calls = 0

    @tool
    def add(a: int, b: int) -> int:
        nonlocal calls
        calls += 1
        return a + b

    store = RecordingStore()
    model = _mock_model(
        [
            _json_response(_tool_payload([("c1", "add", {"a": 2, "b": 3})])),
            _json_response(_text_payload("5")),
        ]
    )
    agent = Agent(model=model, tools=[add], checkpoint_store=store)
    result = await agent.run("2+3?")
    assert result.response.message.content == "5"
    assert calls == 1

    # Boundaries:
    # 1: iter1 before model (running, pending=())
    # 2: iter1 after tool_calls (running, pending=(c1,))
    # 3: iter1 after tool results (running, pending=(), completed_tool_results=(c1,))
    # 4: iter2 before model (running, pending=())
    # 5: completed (completed)
    assert [s.sequence for s in store.history] == [1, 2, 3, 4, 5]
    assert store.history[0].status == "running"
    assert store.history[0].pending_tool_calls == ()
    assert len(store.history[1].pending_tool_calls) == 1
    assert store.history[1].pending_tool_calls[0].id == "c1"
    assert store.history[2].pending_tool_calls == ()
    assert len(store.history[2].completed_tool_results) == 1
    assert store.history[2].completed_tool_results[0][0] == "c1"
    assert store.history[2].tool_executions == 1
    assert store.history[4].status == "completed"

    run_id = store.history[0].run_id
    loaded = await agent.load_checkpoint(run_id)
    assert loaded == store.history[-1]
    # Loading checkpoint must NOT execute tools
    assert calls == 1


@pytest.mark.asyncio
async def test_agent_astream_checkpoint_boundaries_no_incomplete_tool_calls() -> None:
    @tool
    def echo(msg: str) -> str:
        return msg

    store = RecordingStore()
    # Stream 1: fragmented tool call across chunks, then text in stream 2
    stream1 = _sse_response(
        [
            {
                "id": "s1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "ech", "arguments": '{"ms'},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "s1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "",
                                    "function": {"name": "o", "arguments": 'g": "hi"}'},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        ]
    )
    stream2 = _sse_response(
        [
            {
                "id": "s2",
                "choices": [
                    {"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}
                ],
            }
        ]
    )

    agent = Agent(model=_mock_model([stream1, stream2]), tools=[echo], checkpoint_store=store)
    chunks = [c async for c in agent.astream("say hi")]
    assert "".join(c.delta for c in chunks) == "done"

    assert [s.sequence for s in store.history] == [1, 2, 3, 4, 5]
    # Only complete reconstructed tool call was saved
    tc_saved = store.history[1].pending_tool_calls[0]
    assert tc_saved.id == "call_1"
    assert tc_saved.name == "echo"
    assert tc_saved.arguments == {"msg": "hi"}
    assert store.history[2].completed_tool_results[0][0] == "call_1"
    assert store.history[4].status == "completed"


@pytest.mark.asyncio
async def test_failure_and_cancellation_checkpoints_in_run_and_astream() -> None:
    # 1. Failure in Agent.run()
    store_fail = RecordingStore()
    agent_fail = Agent(
        model=_mock_model([_json_response({"error": {"message": "boom"}}, status=500)]),
        checkpoint_store=store_fail,
    )
    with pytest.raises(Exception):
        await agent_fail.run("hi")
    assert store_fail.history[-1].status == "failed"

    # 2. Failure in Agent.astream()
    store_sfail = RecordingStore()
    agent_sfail = Agent(
        model=_mock_model([_json_response({"error": {"message": "boom"}}, status=500)]),
        checkpoint_store=store_sfail,
    )
    with pytest.raises(Exception):
        async for _ in agent_sfail.astream("hi"):
            pass
    assert store_sfail.history[-1].status == "failed"

    # 3. Cancellation in Agent.run()
    started = asyncio.Event()

    @tool
    async def slow() -> str:
        started.set()
        await asyncio.sleep(10)
        return "ok"

    store_cancel = RecordingStore()
    agent_cancel = Agent(
        model=_mock_model([_json_response(_tool_payload([("c1", "slow", {})]))]),
        tools=[slow],
        checkpoint_store=store_cancel,
    )
    task = asyncio.create_task(agent_cancel.run("go"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store_cancel.history[-1].status == "cancelled"

    # 4. Cancellation in Agent.astream()
    started2 = asyncio.Event()

    @tool
    async def slow2() -> str:
        started2.set()
        await asyncio.sleep(10)
        return "ok"

    store_scancel = RecordingStore()
    stream_tc = _sse_response(
        [
            {
                "id": "s1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "function": {"name": "slow2", "arguments": "{}"},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        ]
    )
    agent_scancel = Agent(
        model=_mock_model([stream_tc]),
        tools=[slow2],
        checkpoint_store=store_scancel,
    )

    async def consume() -> None:
        async for _ in agent_scancel.astream("go"):
            pass

    task2 = asyncio.create_task(consume())
    await started2.wait()
    task2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task2
    assert store_scancel.history[-1].status == "cancelled"


@pytest.mark.asyncio
async def test_hitl_compatibility_with_agent_state_checkpointing() -> None:
    @tool(requires_approval=True)
    def deploy(env: str) -> str:
        return f"deployed:{env}"

    store = RecordingStore()
    model = _mock_model(
        [
            _json_response(_tool_payload([("c1", "deploy", {"env": "prod"})])),
            _json_response(_text_payload("all done")),
        ]
    )
    agent = Agent(model=model, tools=[deploy], checkpoint_store=store)
    res1 = await agent.run("deploy prod")
    assert res1.termination_reason == "awaiting_approval"
    assert res1.pending_state is not None
    assert store.history[-1].status == "awaiting_approval"

    res2 = await agent.resume_from_checkpoint(
        res1.pending_state.run_id,
        [ApprovalResponse(tool_call_id="c1", decision="approve")],
    )
    assert res2.termination_reason == "completed"
    assert res2.response.message.content == "all done"
