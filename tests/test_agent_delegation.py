"""Tests for Phase 10B: Delegation & Result Contracts."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from slimstack import (
    Agent,
    DelegationError,
    DelegationResult,
    Model,
    ToolRegistry,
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


def test_delegation_result_frozen_and_validation() -> None:
    dr = DelegationResult(
        agent_name="researcher",
        run_id="abc123",
        content="done",
        parsed_output={"k": 1},
        iterations=2,
        tool_executions=1,
        termination_reason="completed",
    )
    assert dr.agent_name == "researcher"
    assert dr.run_id == "abc123"
    with pytest.raises(ValidationError):
        dr.agent_name = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        DelegationResult(agent_name="x", iterations=-1)


@pytest.mark.asyncio
async def test_return_result_false_vs_true_textual_and_structured() -> None:
    class Report(BaseModel):
        summary: str
        confidence: float

    @tool
    def helper() -> str:
        return "fact"

    # 1. Textual output with return_result=False vs True
    child_text = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c1", "helper", {})])),
                _json_response(_text_payload("final text")),
                _json_response(_tool_payload([("c2", "helper", {})])),
                _json_response(_text_payload("final text")),
            ]
        ),
        tools=[helper],
    )
    t_simple = child_text.as_tool("worker", "Work.", return_result=False)
    t_rich = child_text.as_tool("worker_rich", "Work.", return_result=True)
    reg = ToolRegistry([t_simple, t_rich])

    r_simple = await reg.aexecute(ToolCall(id="1", name="worker", arguments={"task": "go"}))
    assert r_simple.success is True
    assert r_simple.raw_output == "final text"
    assert r_simple.content == "final text"

    r_rich = await reg.aexecute(ToolCall(id="2", name="worker_rich", arguments={"task": "go"}))
    assert r_rich.success is True
    assert isinstance(r_rich.raw_output, DelegationResult)
    dr = r_rich.raw_output
    assert dr.agent_name == "worker_rich"
    assert isinstance(dr.run_id, str) and len(dr.run_id) > 0
    assert dr.content == "final text"
    assert dr.parsed_output is None
    assert dr.iterations == 2
    assert dr.tool_executions == 1
    assert dr.termination_reason == "completed"

    # 2. Structured output preserved in DelegationResult
    child_struct = Agent(
        model=_mock_model(
            [_json_response(_text_payload('{"summary": "ok", "confidence": 0.9}'))]
        ),
        output_type=Report,
    )
    t_struct = child_struct.as_tool("analyst", "Analyze.", return_result=True)
    reg2 = ToolRegistry([t_struct])
    r_struct = await reg2.aexecute(
        ToolCall(id="3", name="analyst", arguments={"task": "analyze"})
    )
    assert r_struct.success is True
    assert isinstance(r_struct.raw_output, DelegationResult)
    assert isinstance(r_struct.raw_output.parsed_output, Report)
    assert r_struct.raw_output.parsed_output.summary == "ok"


@pytest.mark.asyncio
async def test_delegation_error_and_cancellation_and_requires_approval() -> None:
    failing_child = Agent(
        model=_mock_model([_json_response({"error": {"message": "server err"}}, status=500)])
    )
    t_fail = failing_child.as_tool(
        "fail_child", "Fails.", requires_approval=True, return_result=True
    )
    assert t_fail.requires_approval is True

    # Direct invocation raises DelegationError with agent_name and cause
    with pytest.raises(DelegationError) as exc_info:
        await t_fail.acall_with_kwargs({"task": "boom"})
    assert exc_info.value.agent_name == "fail_child"
    assert exc_info.value.cause is not None

    # ToolRegistry isolates DelegationError into ToolResult(success=False)
    reg = ToolRegistry([t_fail])
    tr = await reg.aexecute(ToolCall(id="1", name="fail_child", arguments={"task": "boom"}))
    assert tr.success is False
    assert "fail_child" in tr.content

    # awaiting_approval inside child raises DelegationError
    @tool(requires_approval=True)
    def dangerous() -> str:
        return "ran"

    hitl_child = Agent(
        model=_mock_model([_json_response(_tool_payload([("c1", "dangerous", {})]))]),
        tools=[dangerous],
    )
    t_hitl = hitl_child.as_tool("hitl_child", "Needs approval.", return_result=True)
    with pytest.raises(DelegationError, match="awaiting approval"):
        await t_hitl.acall_with_kwargs({"task": "run"})

    # Cancellation propagates directly
    started = asyncio.Event()

    @tool
    async def wait_forever() -> str:
        started.set()
        await asyncio.sleep(10)
        return "never"

    slow_child = Agent(
        model=_mock_model([_json_response(_tool_payload([("c1", "wait_forever", {})]))]),
        tools=[wait_forever],
    )
    t_slow = slow_child.as_tool("slow", "Slow.", return_result=True)
    task = asyncio.create_task(t_slow.acall_with_kwargs({"task": "wait"}))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
