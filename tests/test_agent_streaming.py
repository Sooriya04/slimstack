"""Tests for Model.astream tool-call delta forwarding and Agent.astream()."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest

from slimstack import Agent, Model, ModelError, tool
from slimstack.types import StreamChunk, ToolCallDelta


def _sse_response(events: list[dict[str, object] | str], status_code: int = 200) -> httpx.Response:
    lines: list[str] = []
    for ev in events:
        if isinstance(ev, str):
            lines.append(f"data: {ev}\n\n")
        else:
            lines.append(f"data: {json.dumps(ev)}\n\n")
    lines.append("data: [DONE]\n\n")
    return httpx.Response(
        status_code,
        content="".join(lines).encode("utf-8"),
        headers={"Content-Type": "text/event-stream"},
    )


@pytest.mark.asyncio
async def test_astream_text_only() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_response(
            [
                {"choices": [{"delta": {"content": "Hello "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}]},
            ]
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=client) as model:
        agent = Agent(model=model, system_prompt="Be brief.")
        chunks = [c async for c in agent.astream("Hi")]
        assert "".join(c.delta for c in chunks) == "Hello world"
        assert chunks[-1].finish_reason == "stop"


@pytest.mark.asyncio
async def test_astream_single_and_multiple_chunked_tool_calls() -> None:
    executed: list[tuple[str, int, int]] = []

    @tool
    def add(a: int, b: int) -> int:
        """Add two ints."""
        executed.append(("add", a, b))
        return a + b

    @tool
    def mul(a: int, b: int) -> int:
        """Multiply two ints."""
        executed.append(("mul", a, b))
        return a * b

    turn = 0
    seen_histories: list[list[dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_histories.append(body["messages"])

        if turn == 1:
            return _sse_response(
                [
                    "not-valid-json",
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "c0", "function": {"name": "ad", "arguments": '{"a":'}},
                                        {"index": 1, "id": "c1", "function": {"name": "mul", "arguments": '{"a": 3'}},
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "function": {"name": "d", "arguments": ' 2, "b": 3}'}},
                                        {"index": 1, "function": {"arguments": ', "b": 4}'}},
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                ]
            )

        return _sse_response(
            [
                {"choices": [{"delta": {"content": "5 and 12"}, "finish_reason": "stop"}]},
            ]
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=client) as model:
        agent = Agent(model=model, tools=[add, mul])
        chunks = [c async for c in agent.astream("Compute")]

    assert executed == [("add", 2, 3), ("mul", 3, 4)]
    assert turn == 2
    assert "".join(c.delta for c in chunks) == "5 and 12"
    # Second turn must include assistant tool_calls + 2 tool messages
    roles = [m["role"] for m in seen_histories[1]]
    assert roles == ["user", "assistant", "tool", "tool"]


@pytest.mark.asyncio
async def test_astream_malformed_tool_arguments_recovers() -> None:
    @tool
    def ping(x: int) -> int:
        """Ping."""
        return x

    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "bad1", "function": {"name": "ping", "arguments": "{bad-json"}}
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        body = json.loads(request.content.decode("utf-8"))
        tool_msg = body["messages"][-1]
        assert tool_msg["role"] == "tool"
        assert "Invalid arguments" in tool_msg["content"]
        return _sse_response([{"choices": [{"delta": {"content": "recovered"}, "finish_reason": "stop"}]}])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=client) as model:
        agent = Agent(model=model, tools=[ping])
        chunks = [c async for c in agent.astream("Test bad args")]
        assert "".join(c.delta for c in chunks) == "recovered"


@pytest.mark.asyncio
async def test_astream_max_iterations_and_errors() -> None:
    @tool
    def noop() -> str:
        """No-op."""
        return "ok"

    def loop_handler(request: httpx.Request) -> httpx.Response:
        return _sse_response(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "c", "function": {"name": "noop", "arguments": "{}"}}
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ]
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(loop_handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=client) as model:
        agent = Agent(model=model, tools=[noop], max_iterations=2)
        chunks = [c async for c in agent.astream("Loop forever")]
        assert len(chunks) == 2

    def err_handler(request: httpx.Request) -> httpx.Response:
        return _sse_response([{"error": {"message": "rate limit"}}])

    err_client = httpx.AsyncClient(transport=httpx.MockTransport(err_handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=err_client) as err_model:
        err_agent = Agent(model=err_model)
        with pytest.raises(ModelError, match="rate limit"):
            async for _ in err_agent.astream("Fail"):
                pass


@pytest.mark.asyncio
async def test_astream_cancellation_and_cleanup() -> None:
    closed = False

    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "part1"}}]}\n\n'
            await asyncio.sleep(5)
            yield b'data: [DONE]\n\n'

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=SlowStream())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=client) as model:
        agent = Agent(model=model)
        gen = agent.astream("Slow")
        first = await anext(gen)
        assert first.delta == "part1"
        await gen.aclose()
        assert closed is True


def test_stream_chunk_backward_compatibility() -> None:
    c = StreamChunk(delta="hi")
    assert c.delta == "hi"
    assert c.tool_calls is None
    d = ToolCallDelta(index=0, id="1", name="fn", arguments_delta="{}")
    assert d.index == 0


@pytest.mark.asyncio
async def test_astream_empty_history_concurrent_isolation_and_task_cancel() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_text = body["messages"][-1]["content"]
        if body.get("stream"):
            return _sse_response(
                [{"choices": [{"delta": {"content": f"reply:{user_text}"}, "finish_reason": "stop"}]}]
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"reply:{user_text}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=client) as model:
        agent = Agent(model=model)

        with pytest.raises(ValueError, match="empty message history"):
            async for _ in agent.astream([]):
                pass

        async def collect(prompt: str) -> str:
            return "".join([c.delta async for c in agent.astream(prompt)])

        r1, r2 = await asyncio.gather(collect("one"), collect("two"))
        assert r1 == "reply:one"
        assert r2 == "reply:two"

        # Consistency with Agent.run()
        run_res = await agent.run("one")
        assert run_res.content == r1

    # Task cancellation closes underlying stream
    closed = False

    class HangStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "start"}}]}\n\n'
            await asyncio.sleep(10)

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    hang_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, stream=HangStream()))
    )
    async with Model(model="gpt-4o-mini", api_key="test-key", client=hang_client) as hang_model:
        hang_agent = Agent(model=hang_model)
        got_first = asyncio.Event()

        async def consume() -> None:
            async for _ in hang_agent.astream("hang"):
                got_first.set()

        task = asyncio.create_task(consume())
        await got_first.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed is True


@pytest.mark.asyncio
async def test_astream_parallel_async_tools_preserve_order() -> None:
    """Agent.astream() executes reconstructed tool calls concurrently and preserves order in history."""
    first_started = asyncio.Event()
    second_done = asyncio.Event()
    completion_order: list[str] = []

    @tool
    async def slow_a() -> str:
        first_started.set()
        await second_done.wait()
        completion_order.append("a")
        return "A"

    @tool
    async def fast_b() -> str:
        await first_started.wait()
        completion_order.append("b")
        second_done.set()
        return "B"

    turn = 0
    seen_histories: list[list[dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_histories.append(body["messages"])
        if turn == 1:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "call_a", "function": {"name": "slow_a", "arguments": "{}"}},
                                        {"index": 1, "id": "call_b", "function": {"name": "fast_b", "arguments": "{}"}},
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        return _sse_response([{"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]}])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=client) as model:
        agent = Agent(model=model, tools=[slow_a, fast_b])
        chunks = [c async for c in agent.astream("Go")]

    assert "".join(c.delta for c in chunks) == "done"
    assert completion_order == ["b", "a"]
    turn2_messages = seen_histories[1]
    assert [m["tool_call_id"] for m in turn2_messages[-2:]] == ["call_a", "call_b"]
    assert [m["content"] for m in turn2_messages[-2:]] == ["A", "B"]


@pytest.mark.asyncio
async def test_astream_fragmented_ids_mixed_sync_async_limit_and_partial_failure() -> None:
    """Fragmented IDs/names/args, mixed sync/async, concurrency limit, partial failures, and usage."""
    import threading

    lock = threading.Lock()
    active = 0
    max_active = 0

    @tool
    def sync_ok(x: int) -> str:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        threading.Event().wait(0.01)
        with lock:
            active -= 1
        return f"sync:{x}"

    @tool
    async def async_fail() -> str:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        await asyncio.sleep(0)
        with lock:
            active -= 1
        raise RuntimeError("async_boom")

    turn = 0
    seen_histories: list[list[dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_histories.append(body["messages"])
        if turn == 1:
            return _sse_response(
                [
                    {"choices": [{"delta": {"content": "Checking... "}, "finish_reason": None}]},
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "call_", "function": {"name": "sync_", "arguments": '{"x":'}},
                                        {"index": 1, "id": "id_", "function": {"name": "async_"}},
                                        {"index": 2, "id": "id_unk", "function": {"name": "missing_tool", "arguments": "{}"}},
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "0", "function": {"name": "ok", "arguments": " 42}"}},
                                        {"index": 1, "id": "1", "function": {"name": "fail", "arguments": "{}"}},
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    },
                ]
            )
        return _sse_response(
            [
                {
                    "choices": [{"delta": {"content": "Done."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
                }
            ]
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=client) as model:
        agent = Agent(model=model, tools=[sync_ok, async_fail], max_tool_concurrency=2)
        chunks = [c async for c in agent.astream("Run mixed")]

    assert "".join(c.delta for c in chunks) == "Checking... Done."
    usages = [c.usage for c in chunks if c.usage is not None]
    assert len(usages) == 2
    assert usages[0].total_tokens == 15
    assert usages[1].total_tokens == 22
    assert max_active <= 2

    # Turn 2 history has all 3 tool messages in index order with reconstructed fragmented IDs
    tool_msgs = seen_histories[1][-3:]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_0", "id_1", "id_unk"]
    assert tool_msgs[0]["content"] == "sync:42"
    assert "async_boom" in str(tool_msgs[1]["content"])
    assert "not registered" in str(tool_msgs[2]["content"])


@pytest.mark.asyncio
async def test_astream_consecutive_rounds_and_cancellation_behavior() -> None:
    """Multi-round streaming tool calls work, and cancellation mid-tool or mid-stream leaves no orphans."""
    @tool
    async def step_tool(step: int) -> str:
        await asyncio.sleep(0)
        return f"step_{step}"

    turn = 0

    def multi_handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "delta": {"tool_calls": [{"index": 0, "id": "t1", "function": {"name": "step_tool", "arguments": '{"step": 1}'}}]},
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        if turn == 2:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "delta": {"tool_calls": [{"index": 0, "id": "t2", "function": {"name": "step_tool", "arguments": '{"step": 2}'}}]},
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        return _sse_response([{"choices": [{"delta": {"content": "all_rounds_done"}, "finish_reason": "stop"}]}])

    client = httpx.AsyncClient(transport=httpx.MockTransport(multi_handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=client) as model:
        agent = Agent(model=model, tools=[step_tool])
        chunks = [c async for c in agent.astream("Multi")]
    assert turn == 3
    assert "".join(c.delta for c in chunks) == "all_rounds_done"

    # Cancellation during parallel tool execution in astream()
    tool_started = asyncio.Event()

    @tool
    async def slow_tool() -> str:
        tool_started.set()
        await asyncio.sleep(10)
        return "never"

    def cancel_handler(request: httpx.Request) -> httpx.Response:
        return _sse_response(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "c0", "function": {"name": "slow_tool", "arguments": "{}"}},
                                    {"index": 1, "id": "c1", "function": {"name": "slow_tool", "arguments": "{}"}},
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ]
        )

    before_tasks = set(asyncio.all_tasks())
    c_client = httpx.AsyncClient(transport=httpx.MockTransport(cancel_handler))
    async with Model(model="gpt-4o-mini", api_key="test-key", client=c_client) as c_model:
        c_agent = Agent(model=c_model, tools=[slow_tool], max_tool_concurrency=1)

        async def consume() -> None:
            async for _ in c_agent.astream("Cancel tools"):
                pass

        task = asyncio.create_task(consume())
        await tool_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    await asyncio.sleep(0)
    assert (set(asyncio.all_tasks()) - before_tasks) == set()

    # Incomplete streamed tool calls (stream closed early) are never executed
    executed_incomplete = False

    @tool
    async def should_not_run() -> str:
        nonlocal executed_incomplete
        executed_incomplete = True
        return "ran"

    class PartialToolStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "p0", "function": {"name": "should_not_run", "arguments": "{\\"a\\":"}}]}}]}\n\n'
            await asyncio.sleep(10)

        async def aclose(self) -> None:
            pass

    p_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, stream=PartialToolStream()))
    )
    async with Model(model="gpt-4o-mini", api_key="test-key", client=p_client) as p_model:
        p_agent = Agent(model=p_model, tools=[should_not_run])
        gen = p_agent.astream("Partial")
        _ = await anext(gen)
        await gen.aclose()

    assert executed_incomplete is False
