"""Comprehensive tests for Phase 5D failure handling and recovery across SlimStack."""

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
    MemoryOperationError,
    Model,
    ModelError,
    RetryPolicy,
    tool,
)
from slimstack.types import Message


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


@pytest.mark.asyncio
async def test_partial_parallel_tool_failures_isolated_and_recovered() -> None:
    """Mixed ok, raising, timing-out, and unknown tools preserve ok result and order."""
    @tool
    async def good_tool(v: str) -> str:
        return f"ok:{v}"

    @tool
    async def bad_tool() -> str:
        raise RuntimeError("boom")

    @tool
    async def slow_tool() -> str:
        await asyncio.sleep(5)
        return "never"

    turn = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                json=_tool_turn(
                    [
                        ("c_good", "good_tool", {"v": "1"}),
                        ("c_bad", "bad_tool", {}),
                        ("c_slow", "slow_tool", {}),
                        ("c_unk", "missing", {}),
                    ]
                ),
            )
        return httpx.Response(200, json=_ok_json("recovered_from_partial"))

    mem = ConversationBufferMemory()
    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(model=m, tools=[good_tool, bad_tool, slow_tool], memory=mem, tool_timeout=0.02)

    res = await agent.run("Test partial")
    assert res.content == "recovered_from_partial"
    assert res.messages[2].content == "ok:1"
    assert "boom" in (res.messages[3].content or "")
    assert "timed out" in (res.messages[4].content or "")
    assert "not registered" in (res.messages[5].content or "")
    assert len(await mem.get_messages()) == 7


@pytest.mark.asyncio
async def test_combined_partial_tools_then_retry_exhaustion_preserves_caller_and_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fast_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    @tool
    async def ping() -> str:
        return "pong"

    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json=_tool_turn([("c1", "ping", {})]))
        return httpx.Response(503, text="upstream down")

    mem = ConversationBufferMemory()
    await mem.add(Message(role="user", content="prior"))
    caller_msgs = [Message(role="user", content="new turn")]
    caller_snapshot = list(caller_msgs)

    m = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=RetryPolicy(max_attempts=2, initial_delay=0.01, max_delay=0.1, jitter=0.0),
    )
    agent = Agent(model=m, tools=[ping], memory=mem)

    with pytest.raises(ModelError) as exc_info:
        await agent.run(caller_msgs)
    assert exc_info.value.status_code == 503
    assert calls == 3  # 1 initial + 2 retry attempts on turn 2
    assert caller_msgs == caller_snapshot
    assert [msg.content for msg in await mem.get_messages()] == ["prior"]


@pytest.mark.asyncio
async def test_memory_load_and_save_failures_wrap_cleanly_and_rollback() -> None:
    class FailingLoadMemory:
        async def add(self, message: Message) -> None:
            pass

        async def get_messages(self) -> list[Message]:
            raise ConnectionError("redis unreachable")

    model_called = False

    def ok_handler(req: httpx.Request) -> httpx.Response:
        nonlocal model_called
        model_called = True
        return httpx.Response(200, json=_ok_json("ok"))

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)))

    # 1. Load failure in run() and astream()
    a_load = Agent(model=m, memory=FailingLoadMemory())
    with pytest.raises(MemoryOperationError) as exc_load:
        await a_load.run("hi")
    assert exc_load.value.operation == "load"
    assert isinstance(exc_load.value.__cause__, ConnectionError)
    assert model_called is False

    with pytest.raises(MemoryOperationError) as exc_stream_load:
        async for _ in a_load.astream("hi"):
            pass
    assert exc_stream_load.value.operation == "load"
    assert model_called is False

    # 2. Save failure mid-turn rolls back partial messages in memory
    class FlakySaveMemory(ConversationBufferMemory):
        def __init__(self) -> None:
            super().__init__()
            self._fail_on_assistant = False

        async def add(self, message: Message) -> None:
            if self._fail_on_assistant and message.role == "assistant":
                raise OSError("disk full")
            await super().add(message)

    mem = FlakySaveMemory()
    await mem.add(Message(role="user", content="existing_1"))
    await mem.add(Message(role="assistant", content="existing_2"))
    mem._fail_on_assistant = True

    a_save = Agent(model=m, memory=mem)
    with pytest.raises(MemoryOperationError) as exc_save:
        await a_save.run("new_prompt")
    assert exc_save.value.operation == "save"
    assert isinstance(exc_save.value.__cause__, OSError)
    # Rolled back: "new_prompt" must NOT remain in memory
    assert [msg.content for msg in await mem.get_messages()] == ["existing_1", "existing_2"]

    # Same rollback guarantee in astream()
    sse = 'data: {"choices": [{"delta": {"content": "streamed"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'
    m_sse = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, content=sse.encode(), headers={"Content-Type": "text/event-stream"})
            )
        ),
    )
    a_stream_save = Agent(model=m_sse, memory=mem)
    with pytest.raises(MemoryOperationError) as exc_stream_save:
        async for _ in a_stream_save.astream("stream_prompt"):
            pass
    assert exc_stream_save.value.operation == "save"
    assert [msg.content for msg in await mem.get_messages()] == ["existing_1", "existing_2"]


@pytest.mark.asyncio
async def test_memory_and_tool_cancellation_not_swallowed() -> None:
    class CancelLoadMemory:
        async def add(self, message: Message) -> None:
            pass

        async def get_messages(self) -> list[Message]:
            raise asyncio.CancelledError()

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json()))))
    with pytest.raises(asyncio.CancelledError):
        await Agent(model=m, memory=CancelLoadMemory()).run("hi")


@pytest.mark.asyncio
async def test_streaming_mid_turn_failure_closes_stream_and_preserves_memory() -> None:
    stream_closed = False
    turn = 0

    class FailTurn2Stream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "partial"}}]}\n\n'
            yield b'data: {"error": {"message": "midstream boom"}}\n\n'

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    @tool
    def echo() -> str:
        return "echoed"

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            sse = (
                'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", '
                '"function": {"name": "echo", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode(), headers={"Content-Type": "text/event-stream"})
        return httpx.Response(200, stream=FailTurn2Stream())

    mem = ConversationBufferMemory()
    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(model=m, tools=[echo], memory=mem)

    seen: list[str] = []
    with pytest.raises(ModelError, match="midstream boom"):
        async for c in agent.astream("Go"):
            seen.append(c.delta)

    assert "".join(seen) == "partial"
    assert stream_closed is True
    assert await mem.get_messages() == []


@pytest.mark.asyncio
async def test_deadline_without_run_timeout_message_is_clean() -> None:
    loop = asyncio.get_running_loop()
    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json()))))
    agent = Agent(model=m, deadline=loop.time() - 1.0)
    with pytest.raises(AgentTimeoutError) as exc_info:
        async for _ in agent.astream("Hi"):
            pass
    assert "Nones" not in str(exc_info.value)
    assert "deadline exceeded" in str(exc_info.value)
