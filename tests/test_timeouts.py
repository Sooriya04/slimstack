"""Comprehensive tests for Phase 5B timeout management across Model, ToolRegistry, and Agent."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from slimstack import (
    Agent,
    AgentTimeoutError,
    ConversationBufferMemory,
    Model,
    ModelError,
    ModelTimeoutError,
    RetryPolicy,
    ToolRegistry,
    run_agent,
    tool,
)
from slimstack.types import Message, ToolCall


def _ok_json(content: str = "ok") -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }


@pytest.mark.parametrize("bad_val", [0, -0.5, True, False, float("nan"), float("inf")])
def test_timeout_validation_rejects_invalid_values(bad_val: Any) -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json())))
    model = Model(model_name="gpt-4o", client=client)

    with pytest.raises(ValueError, match="request_timeout"):
        Model(model_name="gpt-4o", client=client, request_timeout=bad_val)
    with pytest.raises(ValueError, match="model_timeout"):
        Agent(model=model, model_timeout=bad_val)
    with pytest.raises(ValueError, match="tool_timeout"):
        Agent(model=model, tool_timeout=bad_val)
    with pytest.raises(ValueError, match="run_timeout"):
        Agent(model=model, run_timeout=bad_val)


@pytest.mark.asyncio
async def test_registry_aexecute_timeout_validation_and_isolation() -> None:
    @tool
    async def slow() -> str:
        await asyncio.sleep(5)
        return "done"

    registry = ToolRegistry([slow])
    with pytest.raises(ValueError, match="timeout"):
        await registry.aexecute(ToolCall(id="c0", name="slow", arguments={}), timeout=0)

    res = await registry.aexecute(ToolCall(id="c1", name="slow", arguments={}), timeout=0.02)
    assert res.success is False
    assert "timed out" in res.content


@pytest.mark.asyncio
async def test_model_agenerate_request_timeout_does_not_trigger_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    async def slow_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(5)
        return httpx.Response(200, json=_ok_json())

    policy = RetryPolicy(max_attempts=4, initial_delay=0.01, max_delay=0.1, jitter=0.0)
    model = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)),
        retry_policy=policy,
        request_timeout=0.03,
    )

    with pytest.raises(ModelTimeoutError) as exc_info:
        await model.agenerate([Message(role="user", content="hi")])
    assert isinstance(exc_info.value, ModelError)
    assert isinstance(exc_info.value, TimeoutError)
    assert attempts == 1  # request_timeout must not trigger retries

    # Also test timeout during retry backoff sleep stops immediately
    backoff_attempts = 0

    async def fast_503(req: httpx.Request) -> httpx.Response:
        nonlocal backoff_attempts
        backoff_attempts += 1
        return httpx.Response(503, text="busy")

    long_backoff = RetryPolicy(max_attempts=4, initial_delay=5.0, max_delay=5.0, jitter=0.0)
    m_backoff = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(fast_503)),
        retry_policy=long_backoff,
        request_timeout=0.03,
    )
    with pytest.raises(ModelTimeoutError):
        await m_backoff.agenerate([Message(role="user", content="hi")])
    assert backoff_attempts == 1


@pytest.mark.asyncio
async def test_model_astream_request_timeout_closes_stream_and_skips_retries() -> None:
    stream_closed = False
    attempts = 0

    class StallStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n'
            await asyncio.sleep(5)

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(200, stream=StallStream())

    model = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=RetryPolicy(max_attempts=3),
        request_timeout=0.03,
    )

    seen: list[str] = []
    with pytest.raises(ModelTimeoutError):
        async for chunk in model.astream([Message(role="user", content="hi")]):
            seen.append(chunk.delta)

    assert seen == ["hi"]
    assert attempts == 1
    assert stream_closed is True


@pytest.mark.asyncio
async def test_agent_parallel_tool_timeout_isolates_slow_tool() -> None:
    @tool
    async def fast_tool() -> str:
        return "fast_ok"

    @tool
    async def slow_tool() -> str:
        await asyncio.sleep(5)
        return "slow_ok"

    turn = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "c_fast", "type": "function", "function": {"name": "fast_tool", "arguments": "{}"}},
                                    {"id": "c_slow", "type": "function", "function": {"name": "slow_tool", "arguments": "{}"}},
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(200, json=_ok_json("completed_with_partial_timeout"))

    model = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    res = await run_agent(model, "Run both", tools=[fast_tool, slow_tool], tool_timeout=0.03)

    assert res.content == "completed_with_partial_timeout"
    assert res.messages[2].tool_call_id == "c_fast"
    assert res.messages[2].content == "fast_ok"
    assert res.messages[3].tool_call_id == "c_slow"
    assert "timed out" in (res.messages[3].content or "")


@pytest.mark.asyncio
async def test_agent_run_model_timeout_and_run_timeout_preserve_memory() -> None:
    async def slow_model(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json=_ok_json())

    mem = ConversationBufferMemory()
    m1 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(slow_model)))
    a1 = Agent(model=m1, memory=mem, model_timeout=0.03)
    with pytest.raises(ModelTimeoutError):
        await a1.run("Hi")
    assert await mem.get_messages() == []

    # Overall run_timeout across multi-turn (model + slow tool)
    @tool
    async def pause_tool() -> str:
        await asyncio.sleep(5)
        return "never"

    def turn1_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "pause_tool", "arguments": "{}"}}
                            ],
                        }
                    }
                ]
            },
        )

    m2 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(turn1_handler)))
    a2 = Agent(model=m2, tools=[pause_tool], memory=mem, run_timeout=0.03)
    with pytest.raises(AgentTimeoutError) as exc_info:
        await a2.run("Run")
    assert isinstance(exc_info.value, TimeoutError)
    assert await mem.get_messages() == []


@pytest.mark.asyncio
async def test_agent_astream_model_timeout_run_timeout_and_cancellation() -> None:
    stream_closed = False

    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "part"}}]}\n\n'
            await asyncio.sleep(5)

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    m = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, stream=SlowStream()))),
    )
    mem = ConversationBufferMemory()

    # 1. model_timeout in Agent.astream()
    a1 = Agent(model=m, memory=mem, model_timeout=0.03)
    with pytest.raises(ModelTimeoutError):
        async for _ in a1.astream("Go"):
            pass
    assert stream_closed is True
    assert await mem.get_messages() == []

    # 2. run_timeout in Agent.astream()
    stream_closed = False
    a2 = Agent(model=m, memory=mem, run_timeout=0.03)
    with pytest.raises(AgentTimeoutError):
        async for _ in a2.astream("Go"):
            pass
    assert stream_closed is True
    assert await mem.get_messages() == []

    # 3. External task.cancel() propagates CancelledError (never converted to TimeoutError)
    stream_closed = False
    got_first = asyncio.Event()
    a3 = Agent(model=m, memory=mem, model_timeout=5.0, run_timeout=5.0)

    async def consume() -> None:
        async for _ in a3.astream("Go"):
            got_first.set()

    task = asyncio.create_task(consume())
    await got_first.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream_closed is True


@pytest.mark.asyncio
async def test_model_astream_timeout_during_retry_backoff() -> None:
    """Model.astream() request_timeout aborts retry backoff sleep without extra attempts."""
    attempts = 0

    def busy_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="busy")

    model = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(busy_handler)),
        retry_policy=RetryPolicy(max_attempts=4, initial_delay=5.0, max_delay=5.0, jitter=0.0),
        request_timeout=0.03,
    )
    with pytest.raises(ModelTimeoutError):
        async for _ in model.astream([Message(role="user", content="hi")]):
            pass
    assert attempts == 1


@pytest.mark.asyncio
async def test_agent_astream_run_timeout_during_tool_execution() -> None:
    """Agent.astream() run_timeout triggers AgentTimeoutError if tool execution exceeds deadline."""
    @tool
    async def hang_tool() -> str:
        await asyncio.sleep(5)
        return "never"

    def handler(req: httpx.Request) -> httpx.Response:
        sse = (
            'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", '
            '"function": {"name": "hang_tool", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse.encode(), headers={"Content-Type": "text/event-stream"})

    mem = ConversationBufferMemory()
    model = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(model=model, tools=[hang_tool], memory=mem, run_timeout=0.03)

    with pytest.raises(AgentTimeoutError):
        async for _ in agent.astream("Run tool"):
            pass
    assert await mem.get_messages() == []


@pytest.mark.asyncio
async def test_agent_run_model_timeout_aborts_model_retries() -> None:
    """Agent.run() model_timeout cancels Model's retry backoff without additional attempts."""
    attempts = 0

    def busy_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="busy")

    model = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(busy_handler)),
        retry_policy=RetryPolicy(max_attempts=4, initial_delay=5.0, max_delay=5.0, jitter=0.0),
    )
    agent = Agent(model=model, model_timeout=0.03)

    with pytest.raises(ModelTimeoutError):
        await agent.run("Hi")
    assert attempts == 1


@pytest.mark.asyncio
async def test_agent_astream_run_timeout_during_slow_memory_load_and_persist() -> None:
    """Agent.astream() run_timeout bounds both memory retrieval and memory persistence."""
    class SlowLoadMemory:
        async def add(self, message: Message) -> None:
            pass

        async def get_messages(self) -> list[Message]:
            await asyncio.sleep(5)
            return []

    class SlowPersistMemory:
        async def add(self, message: Message) -> None:
            await asyncio.sleep(5)

        async def get_messages(self) -> list[Message]:
            return []

    sse = 'data: {"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'
    model = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, content=sse.encode(), headers={"Content-Type": "text/event-stream"})
            )
        ),
    )

    a_load = Agent(model=model, memory=SlowLoadMemory(), run_timeout=0.03)
    with pytest.raises(AgentTimeoutError):
        async for _ in a_load.astream("Hi"):
            pass

    a_persist = Agent(model=model, memory=SlowPersistMemory(), run_timeout=0.03)
    with pytest.raises(AgentTimeoutError):
        chunks = [c async for c in a_persist.astream("Hi")]
        assert chunks  # pragma: no cover
