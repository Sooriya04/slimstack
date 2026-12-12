"""Phase 8E comprehensive HITL security, failure-injection, concurrency, and regression tests."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from slimstack import (
    Agent,
    ApprovalRequest,
    ApprovalResponse,
    CheckpointError,
    InMemoryCheckpointStore,
    InterruptedRunState,
    Model,
    PendingToolCall,
    ToolError,
    tool,
)
from slimstack.memory.entity import EntityMemory
from slimstack.memory.knowledge_graph import KnowledgeGraphMemory
from slimstack.types.messages import Message, ToolCall


def _mock_model(responses: list[dict[str, Any]]) -> Model:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        item = responses[idx]
        idx += 1
        if "choices" in item and isinstance(item["choices"][0], dict) and "delta" in item["choices"][0]:
            body = f"data: {json.dumps(item)}\n\ndata: [DONE]\n\n"
            return httpx.Response(
                200,
                content=body.encode("utf-8"),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=item)

    return Model(
        model_name="gpt-4o-mini",
        api_key="test-key",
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
                },
                "finish_reason": "tool_calls",
            }
        ]
    }


def _text_resp(text: str) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ]
    }


def test_pending_tool_call_rejects_mismatched_tool_name() -> None:
    tc = ToolCall(id="c1", name="dangerous_tool", arguments={"x": 1})
    with pytest.raises(ValidationError, match="must match"):
        PendingToolCall(tool_call=tc, tool_name="safe_tool", arguments={"x": 1})


@pytest.mark.asyncio
async def test_tampered_checkpoint_missing_schema_hash_rejected() -> None:
    @tool(requires_approval=True)
    def op(x: str) -> str:
        return x

    store = InMemoryCheckpointStore()
    tc = ToolCall(id="c1", name="op", arguments={"x": "1"})
    tampered = InterruptedRunState(
        pause_id="p1",
        run_id="r_tamper",
        iteration=1,
        messages=(
            Message(role="user", content="Go"),
            Message(role="assistant", content=None, tool_calls=(tc,)),
        ),
        turn_messages=(
            Message(role="user", content="Go"),
            Message(role="assistant", content=None, tool_calls=(tc,)),
        ),
        pending_calls=(PendingToolCall(tool_call=tc, tool_name="op", arguments={"x": "1"}),),
        tool_schema_hashes={},  # stripped!
    )
    await store.save(tampered)

    agent = Agent(model=_mock_model([]), tools=[op], checkpoint_store=store)
    with pytest.raises(CheckpointError, match="Missing tool schema hash"):
        await agent.resume_from_checkpoint(
            "r_tamper", [ApprovalResponse(tool_call_id="c1", decision="approve")]
        )


@pytest.mark.asyncio
async def test_approval_policy_exception_propagates_without_tool_execution() -> None:
    executed: list[str] = []

    @tool(requires_approval=True)
    def op(x: str) -> str:
        executed.append(x)
        return x

    class ExplodingPolicy:
        async def evaluate(self, request: ApprovalRequest) -> None:
            raise RuntimeError("policy service unavailable")

    agent = Agent(
        model=_mock_model([_tc_resp([("c1", "op", {"x": "1"})])]),
        tools=[op],
        approval_policy=ExplodingPolicy(),
    )
    with pytest.raises(RuntimeError, match="policy service unavailable"):
        await agent.run("Go")
    assert executed == []


@pytest.mark.asyncio
async def test_invalid_decisions_leave_checkpoint_recoverable() -> None:
    @tool(requires_approval=True)
    def op(x: int) -> str:
        return f"ok:{x}"

    store = InMemoryCheckpointStore()
    agent1 = Agent(
        model=_mock_model([_tc_resp([("c1", "op", {"x": 1})])]),
        tools=[op],
        checkpoint_store=store,
    )
    paused = await agent1.run("Go")
    assert paused.pending_approval is not None
    run_id = paused.pending_approval.run_id

    agent2 = Agent(
        model=_mock_model([_text_resp("Done")]),
        tools=[op],
        checkpoint_store=store,
    )
    # Invalid edit arguments should fail without bricking checkpoint
    with pytest.raises(ValidationError):
        await agent2.resume_from_checkpoint(
            run_id,
            [ApprovalResponse(tool_call_id="c1", decision="edit", modified_arguments={"x": "bad"})],
        )

    with pytest.raises(ValueError, match="Unknown tool_call_id"):
        await agent2.resume_from_checkpoint(
            run_id,
            [ApprovalResponse(tool_call_id="unknown", decision="approve")],
        )

    loaded = await store.load(run_id)
    assert loaded is not None and loaded.status == "awaiting_approval"

    # Subsequent valid decision succeeds
    res = await agent2.resume_from_checkpoint(
        run_id, [ApprovalResponse(tool_call_id="c1", decision="approve")]
    )
    assert res.termination_reason == "completed"
    assert res.content == "Done"


@pytest.mark.asyncio
async def test_stream_pause_saves_checkpoint_before_yielding_awaiting_approval() -> None:
    @tool(requires_approval=True)
    def op(x: str) -> str:
        return x

    store = InMemoryCheckpointStore()
    stream_resp = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "c1",
                            "function": {"name": "op", "arguments": '{"x": "1"}'},
                        }
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
    agent = Agent(model=_mock_model([stream_resp]), tools=[op], checkpoint_store=store)

    run_id: str | None = None
    async for chunk in agent.astream("Go"):
        if chunk.finish_reason == "awaiting_approval":
            assert chunk.approval_request is not None
            run_id = chunk.approval_request.run_id
            break  # break immediately without iterating further

    assert run_id is not None
    loaded = await store.load(run_id)
    assert loaded is not None and loaded.status == "awaiting_approval"


@pytest.mark.asyncio
async def test_resume_respects_max_tool_concurrency_and_tool_errors_and_context_budget() -> None:
    active = 0
    max_seen = 0

    @tool(requires_approval=True)
    async def slow_a(x: str) -> str:
        nonlocal active, max_seen
        active += 1
        max_seen = max(max_seen, active)
        await asyncio.sleep(0.02)
        active -= 1
        return f"a:{x}"

    @tool(requires_approval=True)
    async def boom_b(x: str) -> str:
        nonlocal active, max_seen
        active += 1
        max_seen = max(max_seen, active)
        await asyncio.sleep(0.02)
        active -= 1
        raise RuntimeError("boom")

    agent = Agent(
        model=_mock_model(
            [
                _tc_resp([("c1", "slow_a", {"x": "1"}), ("c2", "boom_b", {"x": "2"})]),
                _text_resp("Recovered"),
            ]
        ),
        tools=[slow_a, boom_b],
        max_tool_concurrency=1,
        max_context_tokens=4000,
        reserve_output_tokens=200,
    )
    paused = await agent.run("Run both")
    assert paused.termination_reason == "awaiting_approval"

    res = await agent.resume(
        paused,
        [
            ApprovalResponse(tool_call_id="c1", decision="approve"),
            ApprovalResponse(tool_call_id="c2", decision="approve"),
        ],
    )
    assert max_seen == 1
    assert res.termination_reason == "completed"
    assert res.content == "Recovered"
    tool_msgs = [m for m in res.messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]
    assert "a:1" in (tool_msgs[0].content or "")
    assert "boom" in (tool_msgs[1].content or "")


@pytest.mark.asyncio
async def test_cancellation_during_checkpoint_resume_transitions_to_cancelled() -> None:
    started = asyncio.Event()

    @tool(requires_approval=True)
    async def hang(x: str) -> str:
        started.set()
        await asyncio.sleep(10)
        return x

    store = InMemoryCheckpointStore()
    agent1 = Agent(
        model=_mock_model([_tc_resp([("c1", "hang", {"x": "1"})])]),
        tools=[hang],
        checkpoint_store=store,
    )
    paused = await agent1.run("Go")
    assert paused.pending_approval is not None
    run_id = paused.pending_approval.run_id

    agent2 = Agent(model=_mock_model([]), tools=[hang], checkpoint_store=store)
    task = asyncio.create_task(
        agent2.resume_from_checkpoint(
            run_id, [ApprovalResponse(tool_call_id="c1", decision="approve")]
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    loaded = await store.load(run_id)
    assert loaded is not None and loaded.status == "cancelled"


@pytest.mark.asyncio
async def test_astream_resume_from_checkpoint_persists_final_messages_and_cleans_lock() -> None:
    @tool(requires_approval=True)
    def op(x: str) -> str:
        return f"done:{x}"

    store = InMemoryCheckpointStore()
    stream_pause = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "c1",
                            "function": {"name": "op", "arguments": '{"x": "1"}'},
                        }
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
    stream_done = {
        "choices": [
            {"delta": {"content": "Finished"}, "finish_reason": "stop"}
        ]
    }
    agent = Agent(
        model=_mock_model([stream_pause, stream_done]),
        tools=[op],
        checkpoint_store=store,
    )
    paused = [c async for c in agent.astream("Go")]
    run_id = paused[-1].approval_request.run_id  # type: ignore[union-attr]

    resumed = [
        c
        async for c in agent.astream_resume_from_checkpoint(
            run_id, [ApprovalResponse(tool_call_id="c1", decision="approve")]
        )
    ]
    assert "".join(c.delta for c in resumed) == "Finished"
    loaded = await store.load(run_id)
    assert loaded is not None and loaded.status == "completed"
    assert loaded.tool_executions == 1
    assert loaded.messages[-1].content == "Finished"
    assert run_id not in agent._resume_locks
    assert run_id not in agent._resume_lock_refs


def test_memory_extractors_parse_single_line_fenced_json() -> None:
    entities = EntityMemory._parse_extracted(
        '```json [{"name": "Alice", "entity_type": "person", "facts": "Engineer"}]```'
    )
    assert entities == [{"name": "Alice", "entity_type": "person", "facts": "Engineer"}]

    triples = KnowledgeGraphMemory._parse_triples(
        '```json [{"subject": "Alice", "predicate": "works_on", "object": "SlimStack"}]```'
    )
    assert triples == [("Alice", "works_on", "SlimStack")]
