"""Comprehensive tests for Phase 5C Agent termination controls."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from slimstack import (
    Agent,
    AgentTerminationError,
    AgentTimeoutError,
    ConversationBufferMemory,
    MaxIterationsError,
    MaxToolExecutionsError,
    Model,
    RetryPolicy,
    run_agent,
    tool,
)


def _ok_json(content: str = "ok") -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }


def _tool_turn(calls: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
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


def _sse_bytes(events: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(ev)}\n\n" for ev in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


@pytest.mark.parametrize("bad_exec", [-1, True, False, "2"])
def test_termination_config_validation(bad_exec: Any) -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json())))
    model = Model(model_name="gpt-4o", client=client)

    with pytest.raises(ValueError, match="max_tool_executions"):
        Agent(model=model, max_tool_executions=bad_exec)

    for bad_deadline in (True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="deadline"):
            Agent(model=model, deadline=bad_deadline)


@pytest.mark.asyncio
async def test_agent_result_termination_reasons_and_raise_on_max_iterations() -> None:
    @tool
    def ping() -> str:
        return "pong"

    # 1. Completed run reports termination_reason="completed" and tool_executions
    turn = 0

    def complete_handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(200, json=_tool_turn([("c1", "ping", {}), ("c2", "ping", {})]))
        return httpx.Response(200, json=_ok_json("finished"))

    m1 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(complete_handler)))
    res1 = await run_agent(m1, "Go", tools=[ping], max_tool_executions=2)
    assert res1.termination_reason == "completed"
    assert res1.tool_executions == 2
    assert res1.max_iterations_reached is False

    # 2. Default max_iterations returns AgentResult with termination_reason="max_iterations"
    m2 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_tool_turn([("c", "ping", {})])))
        ),
    )
    res2 = await Agent(model=m2, tools=[ping], max_iterations=2).run("Loop")
    assert res2.termination_reason == "max_iterations"
    assert res2.max_iterations_reached is True
    assert res2.tool_executions == 2

    # 3. raise_on_max_iterations=True raises MaxIterationsError in run() and astream()
    mem = ConversationBufferMemory()
    a_strict = Agent(model=m2, tools=[ping], max_iterations=2, memory=mem, raise_on_max_iterations=True)
    with pytest.raises(MaxIterationsError) as exc_info:
        await a_strict.run("Loop")
    assert isinstance(exc_info.value, AgentTerminationError)
    assert exc_info.value.reason == "max_iterations"
    assert await mem.get_messages() == []

    def sse_tool_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "c", "function": {"name": "ping", "arguments": "{}"}}
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            ),
            headers={"Content-Type": "text/event-stream"},
        )

    m_sse = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(sse_tool_handler)))
    a_sse_strict = Agent(model=m_sse, tools=[ping], max_iterations=1, memory=mem, raise_on_max_iterations=True)
    with pytest.raises(MaxIterationsError):
        async for _ in a_sse_strict.astream("Loop"):
            pass
    assert await mem.get_messages() == []


@pytest.mark.asyncio
async def test_max_tool_executions_checked_before_batch_in_run_and_astream() -> None:
    executed: list[str] = []

    @tool
    async def work(label: str) -> str:
        executed.append(label)
        return label

    # 1. Parallel batch of 3 exceeds max_tool_executions=2 -> 0 tools execute
    m1 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json=_tool_turn(
                        [
                            ("c1", "work", {"label": "a"}),
                            ("c2", "work", {"label": "b"}),
                            ("c3", "work", {"label": "c"}),
                        ]
                    ),
                )
            )
        ),
    )
    mem1 = ConversationBufferMemory()
    with pytest.raises(MaxToolExecutionsError) as exc1:
        await Agent(model=m1, tools=[work], memory=mem1, max_tool_executions=2).run("Go")
    assert exc1.value.reason == "max_tool_executions"
    assert exc1.value.limit == 2
    assert exc1.value.executed == 0
    assert exc1.value.requested == 3
    assert executed == []
    assert await mem1.get_messages() == []

    # 2. Multi-round in astream(): Turn 1 runs 2 tools, Turn 2 requests 1 more -> blocked before Turn 2 executes
    turn = 0

    def multi_sse(req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {"index": 0, "id": "t1", "function": {"name": "work", "arguments": '{"label": "x"}'}},
                                            {"index": 1, "id": "t2", "function": {"name": "work", "arguments": '{"label": "y"}'}},
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ]
                        }
                    ]
                ),
                headers={"Content-Type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "t3", "function": {"name": "work", "arguments": '{"label": "z"}'}}
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            ),
            headers={"Content-Type": "text/event-stream"},
        )

    mem2 = ConversationBufferMemory()
    m2 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(multi_sse)))
    a2 = Agent(model=m2, tools=[work], memory=mem2, max_tool_executions=2)
    with pytest.raises(MaxToolExecutionsError) as exc2:
        async for _ in a2.astream("Go"):
            pass
    assert executed == ["x", "y"]  # 'z' never ran
    assert exc2.value.executed == 2
    assert exc2.value.requested == 1
    assert await mem2.get_messages() == []


@pytest.mark.asyncio
async def test_execution_deadline_prevents_calls_when_expired_and_interacts_with_retries() -> None:
    model_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal model_calls
        model_calls += 1
        return httpx.Response(200, json=_ok_json("should_not_run"))

    loop = asyncio.get_running_loop()
    past_deadline = loop.time() - 1.0
    m = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=RetryPolicy(max_attempts=3),
    )

    # Expired deadline before run() -> 0 model calls
    with pytest.raises(AgentTimeoutError) as exc1:
        await Agent(model=m, deadline=past_deadline).run("Hi")
    assert exc1.value.reason == "deadline_exceeded"
    assert model_calls == 0

    # Expired deadline before astream() -> 0 model calls
    with pytest.raises(AgentTimeoutError):
        async for _ in Agent(model=m, deadline=past_deadline).astream("Hi"):
            pass
    assert model_calls == 0

    # Tighter deadline overrides looser run_timeout and closes active stream
    stream_closed = False

    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n'
            await asyncio.sleep(5)

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    m_slow = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, stream=SlowStream()))),
    )
    a_tight = Agent(model=m_slow, run_timeout=10.0, deadline=loop.time() + 0.03)
    with pytest.raises(AgentTimeoutError):
        async for _ in a_tight.astream("Go"):
            pass
    assert stream_closed is True
