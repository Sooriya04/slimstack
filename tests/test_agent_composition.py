"""Tests for Phase 10A: Agent Composition (RunnableAgent & Agent.as_tool)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from slimstack import (
    Agent,
    AgentResult,
    ConversationBufferMemory,
    Model,
    RunnableAgent,
    Tool,
    ToolRegistry,
    tool,
)
from slimstack.types.engine import ModelResponse, Usage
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


def _mock_model(
    responses: list[httpx.Response],
    *,
    seen_requests: list[dict[str, Any]] | None = None,
) -> Model:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if seen_requests is not None:
            seen_requests.append(json.loads(request.read()))
        resp = responses[idx]
        idx += 1
        return resp

    return Model(
        model_name="gpt-4o-mini",
        api_key="test-key",
        base_url="https://api.example.com/v1",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def test_runnable_agent_protocol_compatibility() -> None:
    agent = Agent(model=_mock_model([]))
    assert isinstance(agent, RunnableAgent)

    class CustomRunner:
        async def run(
            self,
            input_or_messages: str | Sequence[Message],
            *,
            callbacks: Sequence[Any] | None = None,
            **kwargs: Any,
        ) -> AgentResult:
            return AgentResult(
                response=ModelResponse(
                    message=Message(role="assistant", content="custom"),
                    usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                ),
                messages=(),
                iterations=1,
            )

    assert isinstance(CustomRunner(), RunnableAgent)
    assert not isinstance(object(), RunnableAgent)


def test_agent_as_tool_returns_valid_tool_and_validates_inputs() -> None:
    child = Agent(model=_mock_model([]))
    t = child.as_tool(name="research", description="Research a given topic.")
    assert isinstance(t, Tool)
    assert t.name == "research"
    assert t.description == "Research a given topic."
    assert t.is_async is True
    assert t.schema["function"]["parameters"]["required"] == ["task"]

    with pytest.raises(ValueError, match="Tool name"):
        child.as_tool(name="  ", description="valid")
    with pytest.raises(ValueError, match="Tool description"):
        child.as_tool(name="valid", description="")


@pytest.mark.asyncio
async def test_parent_executes_child_via_tool_registry_and_receives_text() -> None:
    child_requests: list[dict[str, Any]] = []
    child = Agent(
        model=_mock_model(
            [_json_response(_text_payload("SQLite uses WAL mode."))],
            seen_requests=child_requests,
        ),
        system_prompt="Be concise.",
    )
    research_tool = child.as_tool(
        name="research",
        description="Research a given topic.",
    )

    # Direct ToolRegistry execution
    registry = ToolRegistry([research_tool])
    tr = await registry.aexecute(
        ToolCall(id="c0", name="research", arguments={"task": "SQLite WAL"})
    )
    assert tr.success is True
    assert tr.content == "SQLite uses WAL mode."
    assert child_requests[0]["messages"][0] == {"role": "system", "content": "Be concise."}
    assert child_requests[0]["messages"][1] == {"role": "user", "content": "SQLite WAL"}

    # Full parent -> child Agent execution
    child2 = Agent(
        model=_mock_model([_json_response(_text_payload("Child finding: 42"))]),
    )
    parent_requests: list[dict[str, Any]] = []
    parent = Agent(
        model=_mock_model(
            [
                _json_response(
                    _tool_payload([("c1", "research", {"task": "find the answer"})])
                ),
                _json_response(_text_payload("Final: Child finding: 42")),
            ],
            seen_requests=parent_requests,
        ),
        tools=[child2.as_tool(name="research", description="Research a topic.")],
    )
    res = await parent.run("What is the answer?")
    assert res.response.message.content == "Final: Child finding: 42"
    # Parent's second request includes the child's tool result
    assert parent_requests[1]["messages"][-1]["role"] == "tool"
    assert parent_requests[1]["messages"][-1]["content"] == "Child finding: 42"


@pytest.mark.asyncio
async def test_child_structured_output_preserved_for_parent() -> None:
    class Summary(BaseModel):
        topic: str
        score: int

    child = Agent(
        model=_mock_model(
            [_json_response(_text_payload('{"topic": "slimstack", "score": 10}'))]
        ),
        output_type=Summary,
    )
    t = child.as_tool(name="analyze", description="Analyze topic.")
    registry = ToolRegistry([t])
    tr = await registry.aexecute(
        ToolCall(id="c1", name="analyze", arguments={"task": "analyze slimstack"})
    )
    assert tr.success is True
    assert isinstance(tr.raw_output, Summary)
    assert tr.raw_output.topic == "slimstack"
    assert tr.raw_output.score == 10
    assert json.loads(tr.content) == {"topic": "slimstack", "score": 10}


@pytest.mark.asyncio
async def test_child_memory_remains_independent() -> None:
    parent_mem = ConversationBufferMemory()
    child_mem = ConversationBufferMemory()

    child = Agent(
        model=_mock_model([_json_response(_text_payload("child reply"))]),
        memory=child_mem,
    )
    parent = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c1", "worker", {"task": "do work"})])),
                _json_response(_text_payload("parent reply")),
            ]
        ),
        tools=[child.as_tool(name="worker", description="Worker agent.")],
        memory=parent_mem,
    )
    await parent.run("start")

    p_msgs = await parent_mem.get_messages()
    c_msgs = await child_mem.get_messages()
    assert [m.content for m in c_msgs] == ["do work", "child reply"]
    assert p_msgs[0].content == "start"
    assert p_msgs[-1].content == "parent reply"


@pytest.mark.asyncio
async def test_child_error_and_cancellation_propagation() -> None:
    # 1. Execution error becomes ToolResult(success=False) inside ToolRegistry
    failing_child = Agent(
        model=_mock_model([_json_response({"error": {"message": "boom"}}, status=500)])
    )
    registry = ToolRegistry([failing_child.as_tool(name="fail_agent", description="Fails.")])
    tr = await registry.aexecute(
        ToolCall(id="c1", name="fail_agent", arguments={"task": "try"})
    )
    assert tr.success is False
    assert "Error executing tool 'fail_agent'" in tr.content

    # 2. Cancellation propagates cleanly without being swallowed
    started = asyncio.Event()

    @tool
    async def hang() -> str:
        started.set()
        await asyncio.sleep(10)
        return "never"

    slow_child = Agent(
        model=_mock_model([_json_response(_tool_payload([("c1", "hang", {})]))]),
        tools=[hang],
    )
    parent = Agent(
        model=_mock_model(
            [_json_response(_tool_payload([("p1", "slow", {"task": "wait"})]))]
        ),
        tools=[slow_child.as_tool(name="slow", description="Slow child.")],
    )
    task = asyncio.create_task(parent.run("go"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
