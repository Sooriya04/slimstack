"""Tests for Phase 8B approval policy evaluation and execution pausing."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

import httpx
import pytest

from slimstack import (
    Agent,
    ApprovalRequest,
    ApprovalResponse,
    ConversationBufferMemory,
    MaxToolExecutionsError,
    Model,
    run_agent,
    tool,
)


def _mock_model(responses: list[dict[str, Any]], recorded: list[dict[str, Any]] | None = None) -> Model:
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read())
        if recorded is not None:
            recorded.append(body)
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


def _stream_tc_resp(calls: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": idx,
                            "id": cid,
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for idx, (cid, name, args) in enumerate(calls)
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ]
    }


def _text_resp(text: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


class _StaticPolicy:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.requests: list[ApprovalRequest] = []

    async def evaluate(self, request: ApprovalRequest) -> Sequence[ApprovalResponse] | None:
        self.requests.append(request)
        return self._fn(request)


@pytest.mark.asyncio
async def test_agent_without_approval_config_runs_ordinary_tools() -> None:
    @tool
    def ping() -> str:
        return "pong"

    model = _mock_model([_tc_resp([("c1", "ping", {})]), _text_resp("Done")])
    res = await Agent(model=model, tools=[ping]).run("Go")
    assert res.content == "Done"
    assert res.termination_reason == "completed"
    assert res.awaiting_approval is False
    assert res.pending_approval is None


@pytest.mark.asyncio
async def test_approval_required_tool_pauses_with_no_handler_and_preserves_memory() -> None:
    executed: list[str] = []

    @tool(requires_approval=True)
    def delete_item(item_id: str) -> str:
        executed.append(item_id)
        return f"deleted:{item_id}"

    recorded: list[dict[str, Any]] = []
    mem = ConversationBufferMemory()
    model = _mock_model([_tc_resp([("c1", "delete_item", {"item_id": "x1"})])], recorded)
    agent = Agent(model=model, tools=[delete_item], memory=mem)

    res = await agent.run("Delete x1")
    assert executed == []
    assert len(recorded) == 1  # No second iteration
    assert res.awaiting_approval is True
    assert res.termination_reason == "awaiting_approval"
    assert res.tool_executions == 0
    assert res.iterations == 1
    assert res.pending_approval is not None
    assert len(res.pending_approval.pending_calls) == 1
    assert res.pending_approval.pending_calls[0].tool_name == "delete_item"
    assert res.pending_approval.pending_calls[0].arguments == {"item_id": "x1"}
    assert res.messages[-1].role == "assistant"
    assert res.messages[-1].tool_calls is not None
    assert await mem.get_messages() == []


@pytest.mark.asyncio
async def test_unresolved_policy_gates_mixed_batch_without_partial_execution() -> None:
    executed: list[str] = []

    @tool
    def safe_read(key: str) -> str:
        executed.append(f"read:{key}")
        return key

    @tool(requires_approval=True)
    def danger_write(key: str) -> str:
        executed.append(f"write:{key}")
        return key

    @tool(requires_approval=True)
    def danger_delete(key: str) -> str:
        executed.append(f"delete:{key}")
        return key

    policy = _StaticPolicy(lambda req: None)
    model = _mock_model(
        [
            _tc_resp(
                [
                    ("c1", "safe_read", {"key": "k1"}),
                    ("c2", "danger_write", {"key": "k2"}),
                    ("c3", "danger_delete", {"key": "k3"}),
                ]
            )
        ]
    )
    res = await Agent(
        model=model,
        tools=[safe_read, danger_write, danger_delete],
        approval_policy=policy,
    ).run("Do all")

    assert executed == []
    assert res.awaiting_approval is True
    assert res.pending_approval is not None
    assert [p.tool_call.id for p in res.pending_approval.pending_calls] == ["c2", "c3"]
    assert [tc.id for tc in (res.messages[-1].tool_calls or ())] == ["c1", "c2", "c3"]


@pytest.mark.asyncio
async def test_approved_policy_executes_tools_with_concurrency_and_persists_memory() -> None:
    order: list[str] = []

    @tool(requires_approval=True)
    async def op(name: str) -> str:
        await asyncio.sleep(0.01)
        order.append(name)
        return f"ok:{name}"

    policy = _StaticPolicy(
        lambda req: [
            ApprovalResponse(tool_call_id=p.tool_call.id, decision="approve")
            for p in req.pending_calls
        ]
    )
    mem = ConversationBufferMemory()
    model = _mock_model(
        [
            _tc_resp([("c1", "op", {"name": "a"}), ("c2", "op", {"name": "b"})]),
            _text_resp("All done"),
        ]
    )
    res = await run_agent(
        model=model,
        input_or_messages="Run both",
        tools=[op],
        max_tool_concurrency=1,
        memory=mem,
        approval_policy=policy,
    )

    assert res.content == "All done"
    assert res.termination_reason == "completed"
    assert res.tool_executions == 2
    assert order == ["a", "b"]
    assert len(await mem.get_messages()) == 5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_responses_fn", "err_match"),
    [
        (lambda req: [ApprovalResponse(tool_call_id="unknown_id", decision="approve")], "Unexpected tool_call_id"),
        (
            lambda req: [
                ApprovalResponse(tool_call_id=req.pending_calls[0].tool_call.id, decision="approve"),
                ApprovalResponse(tool_call_id=req.pending_calls[0].tool_call.id, decision="approve"),
            ],
            "Duplicate approval decision",
        ),
        (lambda req: [], "Missing approval decisions"),
    ],
)
async def test_invalid_policy_responses_fail_safely_without_executing(
    bad_responses_fn: Any, err_match: str
) -> None:
    executed: list[str] = []

    @tool(requires_approval=True)
    def sensitive() -> str:
        executed.append("ran")
        return "done"

    model = _mock_model([_tc_resp([("c1", "sensitive", {})])])
    agent = Agent(
        model=model,
        tools=[sensitive],
        approval_policy=_StaticPolicy(bad_responses_fn),
    )

    with pytest.raises(ValueError, match=err_match):
        await agent.run("Go")
    assert executed == []


@pytest.mark.asyncio
async def test_astream_pauses_cleanly_without_persisting_memory() -> None:
    executed: list[str] = []

    @tool(requires_approval=True)
    def dangerous(x: str) -> str:
        executed.append(x)
        return x

    mem = ConversationBufferMemory()
    model = _mock_model([_stream_tc_resp([("c1", "dangerous", {"x": "1"})])])
    agent = Agent(model=model, tools=[dangerous], memory=mem)

    chunks = [c async for c in agent.astream("Stream delete")]
    assert executed == []
    assert chunks[-1].finish_reason == "awaiting_approval"
    assert chunks[-1].approval_request is not None
    assert chunks[-1].approval_request.pending_calls[0].tool_name == "dangerous"
    assert await mem.get_messages() == []


@pytest.mark.asyncio
async def test_tool_execution_budget_checked_before_approval_policy() -> None:
    @tool(requires_approval=True)
    def guarded() -> str:
        return "ok"

    policy = _StaticPolicy(lambda req: None)
    model = _mock_model([_tc_resp([("c1", "guarded", {})])])
    agent = Agent(
        model=model,
        tools=[guarded],
        max_tool_executions=0,
        approval_policy=policy,
    )

    with pytest.raises(MaxToolExecutionsError):
        await agent.run("Go")
    assert policy.requests == []

    with pytest.raises(TypeError, match="ApprovalPolicy"):
        Agent(model=model, approval_policy="not-a-policy")  # type: ignore[arg-type]
