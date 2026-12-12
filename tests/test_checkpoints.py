"""Tests for Phase 8D durable checkpoints, persistence, and process-restart recovery."""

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
    ApprovalResponse,
    CheckpointError,
    CheckpointStore,
    ConversationBufferMemory,
    InMemoryCheckpointStore,
    InterruptedRunState,
    Model,
    PendingToolCall,
    tool,
)
from slimstack.checkpoints import validate_checkpoint_transition
from slimstack.types import Message, ToolCall


def _mock_model(responses: list[dict[str, Any]]) -> Model:
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read())
        payload = next(it)
        if body.get("stream"):
            sse = f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n".encode()
            return httpx.Response(200, content=sse)
        return httpx.Response(200, json=payload)

    return Model(
        model_name="test-model",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _tc_resp(calls: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        "choices": [
            {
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
                }
            }
        ]
    }


def _text_resp(text: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


# ---------------------------------------------------------------------------
# Contracts, Serialization & Validation
# ---------------------------------------------------------------------------


def test_interrupted_run_state_frozen_and_json_roundtrip() -> None:
    tc = ToolCall(id="c1", name="delete_item", arguments={"id": "x"})
    pending = PendingToolCall(tool_call=tc, tool_name="delete_item", arguments={"id": "x"})
    state = InterruptedRunState(
        pause_id="p1",
        run_id="r1",
        iteration=1,
        messages=(
            Message(role="user", content="Delete x"),
            Message(role="assistant", content=None, tool_calls=(tc,)),
        ),
        turn_messages=(
            Message(role="user", content="Delete x"),
            Message(role="assistant", content=None, tool_calls=(tc,)),
        ),
        pending_calls=(pending,),
    )
    assert state.checkpoint_version == CHECKPOINT_VERSION

    with pytest.raises(ValidationError):
        state.iteration = 2  # type: ignore[misc]

    restored = InterruptedRunState.model_validate_json(state.model_dump_json())
    assert restored == state

    # Unsupported version and corrupted overlap rejected
    with pytest.raises((ValidationError, CheckpointError), match="Unsupported checkpoint version"):
        InterruptedRunState(
            checkpoint_version=99,
            pause_id="p1",
            run_id="r1",
            iteration=1,
            messages=state.messages,
            turn_messages=state.turn_messages,
            pending_calls=(pending,),
        )

    with pytest.raises((ValidationError, CheckpointError), match="both pending_calls and completed_tool_results"):
        InterruptedRunState(
            pause_id="p1",
            run_id="r1",
            iteration=1,
            messages=state.messages,
            turn_messages=state.turn_messages,
            pending_calls=(pending,),
            completed_tool_results={"c1": Message(role="tool", content="ok", tool_call_id="c1")},
        )


def test_checkpoint_state_transitions() -> None:
    validate_checkpoint_transition("awaiting_approval", "resuming")
    validate_checkpoint_transition("resuming", "completed")
    with pytest.raises(CheckpointError, match="Invalid checkpoint state transition"):
        validate_checkpoint_transition("completed", "resuming")
    with pytest.raises(CheckpointError, match="Invalid checkpoint state transition"):
        validate_checkpoint_transition("cancelled", "resuming")


@pytest.mark.asyncio
async def test_in_memory_checkpoint_store_save_load_delete_and_corrupted() -> None:
    store = InMemoryCheckpointStore()
    assert isinstance(store, CheckpointStore)
    assert await store.load("missing") is None
    assert await store.delete("missing") is False

    tc = ToolCall(id="c1", name="op", arguments={})
    pending = PendingToolCall(tool_call=tc, tool_name="op", arguments={})
    cp = InterruptedRunState(
        pause_id="p1",
        run_id="r1",
        iteration=1,
        messages=(Message(role="user", content="Go"),),
        turn_messages=(Message(role="user", content="Go"),),
        pending_calls=(pending,),
    )
    await store.save(cp)
    assert await store.load("r1") == cp
    assert await store.delete("r1") is True
    assert await store.load("r1") is None

    # Corrupted JSON raises CheckpointError
    store._data["bad"] = "{not valid json"
    with pytest.raises(CheckpointError, match="Failed to deserialize"):
        await store.load("bad")


# ---------------------------------------------------------------------------
# Process-Restart Recovery, Tool Validation, Concurrency & Memory
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_process_restart_recovery_with_fresh_agent_and_memory() -> None:
    executed: list[str] = []

    @tool(requires_approval=True)
    def deploy(env: str) -> str:
        executed.append(env)
        return f"deployed:{env}"

    store = InMemoryCheckpointStore()
    mem1 = ConversationBufferMemory()
    agent1 = Agent(
        model=_mock_model([_tc_resp([("c1", "deploy", {"env": "prod"})])]),
        tools=[deploy],
        memory=mem1,
        checkpoint_store=store,
    )
    paused = await agent1.run("Deploy to prod")
    assert paused.awaiting_approval is True
    assert paused.pending_approval is not None
    run_id = paused.pending_approval.run_id
    assert await mem1.get_messages() == []

    # Simulate process restart with a completely fresh Agent instance
    mem2 = ConversationBufferMemory()
    fresh_agent = Agent(
        model=_mock_model([_text_resp("Deployment complete")]),
        tools=[deploy],
        memory=mem2,
        checkpoint_store=store,
    )
    resumed = await fresh_agent.resume_from_checkpoint(
        run_id,
        [ApprovalResponse(tool_call_id="c1", decision="approve")],
    )
    assert resumed.content == "Deployment complete"
    assert executed == ["prod"]
    assert len(await mem2.get_messages()) == 4

    # Terminal checkpoint cannot be resumed again (prevents duplicate execution)
    loaded = await store.load(run_id)
    assert loaded is not None
    assert loaded.status == "completed"
    with pytest.raises(CheckpointError, match="Invalid checkpoint state transition"):
        await fresh_agent.resume_from_checkpoint(
            run_id,
            [ApprovalResponse(tool_call_id="c1", decision="approve")],
        )


@pytest.mark.asyncio
async def test_recovery_rejects_missing_tool_and_changed_schema() -> None:
    @tool(requires_approval=True)
    def action(target: str) -> str:
        """Act on target."""
        return target

    store = InMemoryCheckpointStore()
    agent1 = Agent(
        model=_mock_model([_tc_resp([("c1", "action", {"target": "a"})])]),
        tools=[action],
        checkpoint_store=store,
    )
    paused = await agent1.run("Go")
    assert paused.pending_approval is not None
    run_id = paused.pending_approval.run_id

    # Missing tool on recovery agent
    agent_missing = Agent(model=_mock_model([]), tools=[], checkpoint_store=store)
    with pytest.raises(CheckpointError, match="not registered"):
        await agent_missing.resume_from_checkpoint(
            run_id, [ApprovalResponse(tool_call_id="c1", decision="approve")]
        )

    # Changed tool schema on recovery agent
    @tool(name="action", requires_approval=True)
    def action_v2(target: str, force: bool = False) -> str:
        """Act on target v2."""
        return target

    agent_changed = Agent(model=_mock_model([]), tools=[action_v2], checkpoint_store=store)
    with pytest.raises(CheckpointError, match="schema for 'action' has changed"):
        await agent_changed.resume_from_checkpoint(
            run_id, [ApprovalResponse(tool_call_id="c1", decision="approve")]
        )


@pytest.mark.asyncio
async def test_concurrent_resume_attempts_prevent_duplicate_execution() -> None:
    executed: list[str] = []

    @tool(requires_approval=True)
    async def slow_op(x: str) -> str:
        await asyncio.sleep(0.03)
        executed.append(x)
        return x

    store = InMemoryCheckpointStore()
    agent1 = Agent(
        model=_mock_model([_tc_resp([("c1", "slow_op", {"x": "1"})])]),
        tools=[slow_op],
        checkpoint_store=store,
    )
    paused = await agent1.run("Go")
    assert paused.pending_approval is not None
    run_id = paused.pending_approval.run_id

    agent2 = Agent(
        model=_mock_model([_text_resp("Done")]),
        tools=[slow_op],
        checkpoint_store=store,
    )
    res1, res2 = await asyncio.gather(
        agent2.resume_from_checkpoint(run_id, [ApprovalResponse(tool_call_id="c1", decision="approve")]),
        agent2.resume_from_checkpoint(run_id, [ApprovalResponse(tool_call_id="c1", decision="approve")]),
        return_exceptions=True,
    )
    successes = [r for r in (res1, res2) if not isinstance(r, BaseException)]
    failures = [r for r in (res1, res2) if isinstance(r, BaseException)]
    assert len(successes) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], CheckpointError)
    assert executed == ["1"]


@pytest.mark.asyncio
async def test_checkpoint_persistence_failure_and_cancellation_and_stream_recovery() -> None:
    @tool(requires_approval=True)
    def step(x: str) -> str:
        return x

    class FailingStore:
        async def save(self, checkpoint: InterruptedRunState) -> None:
            raise OSError("disk full")

        async def load(self, run_id: str) -> InterruptedRunState | None:
            return None

        async def delete(self, run_id: str) -> bool:
            return False

    agent_fail = Agent(
        model=_mock_model([_tc_resp([("c1", "step", {"x": "1"})])]),
        tools=[step],
        checkpoint_store=FailingStore(),
    )
    with pytest.raises(OSError, match="disk full"):
        await agent_fail.run("Go")

    # Streaming pause + cancellation recovery via astream_resume_from_checkpoint
    store = InMemoryCheckpointStore()
    agent_stream = Agent(
        model=_mock_model(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c1",
                                        "function": {"name": "step", "arguments": '{"x": "1"}'},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ]
        ),
        tools=[step],
        checkpoint_store=store,
    )
    paused_chunks = [c async for c in agent_stream.astream("Stream")]
    run_id = paused_chunks[-1].approval_request.run_id  # type: ignore[union-attr]

    fresh_stream = Agent(model=_mock_model([]), tools=[step], checkpoint_store=store)
    res_chunks = [
        c
        async for c in fresh_stream.astream_resume_from_checkpoint(
            run_id, [ApprovalResponse(tool_call_id="c1", decision="cancel")]
        )
    ]
    assert res_chunks[-1].finish_reason == "cancelled"
    loaded = await store.load(run_id)
    assert loaded is not None and loaded.status == "cancelled"
