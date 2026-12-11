"""Integration tests verifying Agent.run() and Agent.astream() with Model retries (Phase 5A.6)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from slimstack import Agent, ConversationBufferMemory, Model, ModelError, RetryPolicy, tool


def _ok_json(content: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def _sse_bytes(events: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(ev)}\n\n" for ev in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


@pytest.mark.asyncio
async def test_agent_run_multiple_failures_and_parallel_tools_execute_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    tool_calls_ran: list[str] = []

    @tool
    async def lookup(item: str) -> str:
        tool_calls_ran.append(item)
        return f"found:{item}"

    model_attempts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal model_attempts
        model_attempts += 1
        # Turn 1: ConnectError, then 503, then 200 with two parallel tool calls
        if model_attempts == 1:
            raise httpx.ConnectError("transient connect")
        if model_attempts == 2:
            return httpx.Response(503, text="busy")
        if model_attempts == 3:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"item": "a"}'}},
                                    {"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": '{"item": "b"}'}},
                                ],
                            }
                        }
                    ]
                },
            )
        # Turn 2: 429, then 200 final answer
        if model_attempts == 4:
            return httpx.Response(429, headers={"Retry-After": "1"}, text="rate limit")
        return httpx.Response(200, json=_ok_json("all done"))

    policy = RetryPolicy(max_attempts=3, initial_delay=0.2, max_delay=2.0, backoff_factor=2.0, jitter=0.0)
    memory = ConversationBufferMemory()
    model = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=policy,
    )
    agent = Agent(model=model, tools=[lookup], memory=memory)

    result = await agent.run("Lookup a and b")
    assert result.content == "all done"
    assert result.iterations == 2  # failed model attempts never increment iterations
    assert model_attempts == 5
    assert tool_calls_ran == ["a", "b"]
    assert sleeps == [0.2, 0.4, 1.0]
    assert [m.role for m in result.messages] == ["user", "assistant", "tool", "tool", "assistant"]

    stored = await memory.get_messages()
    assert len(stored) == 5
    assert [m.role for m in stored] == ["user", "assistant", "tool", "tool", "assistant"]


@pytest.mark.asyncio
async def test_agent_run_exhaustion_and_permanent_failure_leave_memory_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # 1. Retry exhaustion
    attempts_503 = 0

    def h_503(req: httpx.Request) -> httpx.Response:
        nonlocal attempts_503
        attempts_503 += 1
        return httpx.Response(503, text="down")

    policy = RetryPolicy(max_attempts=3, initial_delay=0.1, max_delay=1.0, jitter=0.0)
    mem1 = ConversationBufferMemory()
    m1 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(h_503)), retry_policy=policy)
    agent1 = Agent(model=m1, memory=mem1)

    with pytest.raises(ModelError) as exc1:
        await agent1.run("Hello")
    assert exc1.value.status_code == 503
    assert attempts_503 == 3
    assert sleeps == [0.1, 0.2]
    assert await mem1.get_messages() == []

    # 2. Permanent 401 failure -> no retry
    sleeps.clear()
    attempts_401 = 0

    def h_401(req: httpx.Request) -> httpx.Response:
        nonlocal attempts_401
        attempts_401 += 1
        return httpx.Response(401, text="unauthorized")

    mem2 = ConversationBufferMemory()
    m2 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(h_401)), retry_policy=policy)
    agent2 = Agent(model=m2, memory=mem2)

    with pytest.raises(ModelError) as exc2:
        await agent2.run("Hello")
    assert exc2.value.status_code == 401
    assert attempts_401 == 1
    assert sleeps == []
    assert await mem2.get_messages() == []


@pytest.mark.asyncio
async def test_agent_astream_pre_chunk_retry_and_no_duplicate_tools_or_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    tool_runs = 0

    @tool
    async def ping(val: str) -> str:
        nonlocal tool_runs
        tool_runs += 1
        return f"pong:{val}"

    attempts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        # Turn 1: 503 pre-chunk, then valid streamed tool call
        if attempts == 1:
            return httpx.Response(503, text="busy")
        if attempts == 2:
            return httpx.Response(
                200,
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {"index": 0, "id": "call_p", "function": {"name": "ping", "arguments": '{"val": "x"}'}}
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ]
                        }
                    ]
                ),
            )
        # Turn 2: ConnectTimeout pre-chunk, then streamed final text
        if attempts == 3:
            raise httpx.ConnectTimeout("timeout")
        return httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {"choices": [{"delta": {"content": "Stream "}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "complete"}, "finish_reason": "stop"}]},
                ]
            ),
        )

    policy = RetryPolicy(max_attempts=3, initial_delay=0.25, max_delay=2.0, jitter=0.0)
    memory = ConversationBufferMemory()
    model = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=policy,
    )
    agent = Agent(model=model, tools=[ping], memory=memory)

    chunks = [c async for c in agent.astream("Run")]
    assert "".join(c.delta for c in chunks) == "Stream complete"
    assert attempts == 4
    assert tool_runs == 1
    assert sleeps == [0.25, 0.25]

    stored = await memory.get_messages()
    assert [m.role for m in stored] == ["user", "assistant", "tool", "assistant"]


@pytest.mark.asyncio
async def test_agent_astream_post_chunk_failure_and_cancellation_during_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Post-first-chunk failure propagates without retry or tool execution
    tool_ran = False

    @tool
    async def never_run() -> str:
        nonlocal tool_ran
        tool_ran = True
        return "nope"

    post_attempts = 0
    post_closed = False

    class PostChunkFailStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "hello"}}]}\n\n'
            raise httpx.ReadError("broken pipe")

        async def aclose(self) -> None:
            nonlocal post_closed
            post_closed = True

    def post_handler(req: httpx.Request) -> httpx.Response:
        nonlocal post_attempts
        post_attempts += 1
        return httpx.Response(200, stream=PostChunkFailStream())

    policy = RetryPolicy(max_attempts=3, initial_delay=0.2, max_delay=2.0, jitter=0.0)
    mem = ConversationBufferMemory()
    m1 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(post_handler)),
        retry_policy=policy,
    )
    agent1 = Agent(model=m1, tools=[never_run], memory=mem)

    seen: list[str] = []
    with pytest.raises(ModelError, match="Network error during streaming"):
        async for c in agent1.astream("Go"):
            seen.append(c.delta)

    assert seen == ["hello"]
    assert post_attempts == 1
    assert post_closed is True
    assert tool_ran is False
    assert await mem.get_messages() == []

    # 2. Cancellation during streaming retry backoff propagates cleanly
    sleep_started = asyncio.Event()
    cancel_attempts = 0

    async def blocking_sleep(delay: float) -> None:
        sleep_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(asyncio, "sleep", blocking_sleep)

    def busy_handler(req: httpx.Request) -> httpx.Response:
        nonlocal cancel_attempts
        cancel_attempts += 1
        return httpx.Response(503, text="busy")

    m2 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(busy_handler)),
        retry_policy=policy,
    )
    agent2 = Agent(model=m2, tools=[never_run], memory=mem)

    async def consume() -> None:
        async for _ in agent2.astream("Cancel"):
            pass

    task = asyncio.create_task(consume())
    await sleep_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cancel_attempts == 1
    assert tool_ran is False
    assert await mem.get_messages() == []
