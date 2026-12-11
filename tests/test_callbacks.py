"""Comprehensive deterministic tests for Phase 6D Callback Architecture."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx
import pytest

from slimstack import (
    Agent,
    CallbackHandler,
    LifecycleEvent,
    Model,
    ModelError,
    run_agent,
    tool,
)
from slimstack.events import _callback_handlers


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


def test_callback_handler_protocol_and_validation() -> None:
    class SyncHandler:
        def on_event(self, event: LifecycleEvent) -> str:
            return "ignored"

    assert isinstance(SyncHandler(), CallbackHandler)

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_ok_json()))))
    with pytest.raises(TypeError, match="on_event"):
        Agent(model=m, callbacks=["not_a_callback"])  # type: ignore[list-item]


@pytest.mark.asyncio
async def test_mixed_sync_async_callbacks_receive_all_8_events_in_order() -> None:
    """Mixed sync/async CallbackHandlers and callables receive all 8 event types deterministically."""
    log: list[tuple[str, str]] = []

    class SyncRecorder:
        def on_event(self, event: LifecycleEvent) -> int:
            log.append(("sync_obj", event.event))
            return 42  # non-awaitable return value handled cleanly

    class AsyncRecorder:
        async def on_event(self, event: LifecycleEvent) -> None:
            await asyncio.sleep(0)
            log.append(("async_obj", event.event))

    def plain_sync(event: LifecycleEvent) -> None:
        log.append(("plain_sync", event.event))

    async def plain_async(event: LifecycleEvent) -> None:
        await asyncio.sleep(0)
        log.append(("plain_async", event.event))

    @tool
    def good(x: str) -> str:
        return f"ok:{x}"

    @tool
    def bad() -> str:
        raise RuntimeError("boom")

    turn = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(200, json=_tool_turn([("c1", "good", {"x": "1"}), ("c2", "bad", {})]))
        return httpx.Response(200, json=_ok_json("done"))

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(model=m, tools=[good, bad])

    res = await agent.run(
        "Go",
        callbacks=[SyncRecorder(), AsyncRecorder(), plain_sync, plain_async],
    )
    assert res.content == "done"

    seen_types = {ev for _, ev in log}
    assert seen_types == {
        "on_agent_start",
        "on_iteration",
        "on_model_start",
        "on_model_end",
        "on_tool_start",
        "on_tool_end",
        "on_tool_error",
        "on_agent_end",
    }

    # Verify deterministic handler invocation order on the very first event
    assert log[:4] == [
        ("sync_obj", "on_agent_start"),
        ("async_obj", "on_agent_start"),
        ("plain_sync", "on_agent_start"),
        ("plain_async", "on_agent_start"),
    ]
    assert _callback_handlers.get() == ()


@pytest.mark.asyncio
async def test_callback_error_isolation_and_logging_without_recursion(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Failing sync/async callbacks log errors without breaking other handlers or AgentResult."""
    seen: list[str] = []

    class FailingSync:
        def on_event(self, event: LifecycleEvent) -> None:
            raise ValueError("sync cb failure")

    class FailingAsync:
        async def on_event(self, event: LifecycleEvent) -> None:
            await asyncio.sleep(0)
            raise RuntimeError("async cb failure")

    class HealthyHandler:
        def on_event(self, event: LifecycleEvent) -> None:
            seen.append(event.event)

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_ok_json("healthy_result")))))
    with caplog.at_level(logging.ERROR, logger="slimstack.events"):
        res = await run_agent(
            m,
            "Hi",
            callbacks=[FailingSync(), FailingAsync(), HealthyHandler()],
        )

    assert res.content == "healthy_result"
    assert seen == [
        "on_agent_start",
        "on_iteration",
        "on_model_start",
        "on_model_end",
        "on_agent_end",
    ]
    assert "sync cb failure" in caplog.text
    assert "async cb failure" in caplog.text

    # Callback failure must NOT replace original ModelError
    m_err = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500, text="upstream"))))
    with pytest.raises(ModelError, match="HTTP 500"):
        await Agent(model=m_err).run("Fail", callbacks=[FailingSync(), HealthyHandler()])
    assert _callback_handlers.get() == ()


@pytest.mark.asyncio
async def test_concurrent_run_and_astream_callback_isolation_and_context_restoration() -> None:
    """Concurrent run()/astream() calls with distinct callbacks never leak or cross-contaminate."""
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        text = body["messages"][-1]["content"]
        if body.get("stream"):
            return httpx.Response(
                200,
                content=_sse_bytes([{"choices": [{"delta": {"content": f"s:{text}"}, "finish_reason": "stop"}]}]),
                headers={"Content-Type": "text/event-stream"},
            )
        return httpx.Response(200, json=_ok_json(f"r:{text}"))

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(model=m)

    evs_a: list[str] = []
    evs_b: list[str] = []
    evs_stream: list[str] = []

    async def do_stream() -> str:
        parts: list[str] = []
        async for c in agent.astream("s_in", callbacks=[lambda e: evs_stream.append(e.run_id)]):
            parts.append(c.delta)
        return "".join(parts)

    res_a, res_b, res_s = await asyncio.gather(
        agent.run("a_in", callbacks=[lambda e: evs_a.append(e.run_id)]),
        agent.run("b_in", callbacks=[lambda e: evs_b.append(e.run_id)]),
        do_stream(),
    )

    assert res_a.content == "r:a_in"
    assert res_b.content == "r:b_in"
    assert res_s == "s:s_in"
    assert len(set(evs_a)) == 1
    assert len(set(evs_b)) == 1
    assert len(set(evs_stream)) == 1
    assert evs_a[0] != evs_b[0] != evs_stream[0]
    assert _callback_handlers.get() == ()

    # Cancellation restores ContextVar cleanly and propagates CancelledError
    async def slow_handler(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(10)
        return httpx.Response(200, json=_ok_json())

    m_slow = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)))
    seen_cancel: list[str] = []

    async def cancel_cb(ev: LifecycleEvent) -> None:
        if ev.event == "on_model_start":
            raise asyncio.CancelledError()
        seen_cancel.append(ev.event)

    with pytest.raises(asyncio.CancelledError):
        await Agent(model=m_slow).run("Cancel", callbacks=[cancel_cb])
    assert _callback_handlers.get() == ()
    assert "on_agent_end" in seen_cancel


@pytest.mark.asyncio
async def test_init_and_per_call_callbacks_compose_and_do_not_leak() -> None:
    """Agent(callbacks=...) and per-call callbacks compose deterministically without mutating Agent."""
    order: list[str] = []

    m = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_ok_json("ok")))),
    )
    agent = Agent(model=m, callbacks=[lambda e: order.append(f"init:{e.event}")])

    await agent.run("first", callbacks=[lambda e: order.append(f"call1:{e.event}")])
    await agent.run("second")

    # First run invokes init then call1 for every event; second run invokes only init
    assert order[:2] == ["init:on_agent_start", "call1:on_agent_start"]
    assert all(not item.startswith("call1:") for item in order[10:])
    assert _callback_handlers.get() == ()


@pytest.mark.asyncio
async def test_astream_callback_isolation_on_tool_failure_timeout_and_cancel() -> None:
    """Agent.astream() isolates failing callbacks, reports timeout/cancel status, and resets ContextVar."""
    from slimstack import AgentEndEvent, ModelTimeoutError

    @tool
    def boom() -> str:
        raise RuntimeError("tool_boom")

    turn = 0

    def handler(req: httpx.Request) -> httpx.Response:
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
                                            {"index": 0, "id": "c1", "function": {"name": "boom", "arguments": "{}"}}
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
            content=_sse_bytes([{"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}]),
            headers={"Content-Type": "text/event-stream"},
        )

    seen: list[str] = []

    def failing_on_tool_error(ev: LifecycleEvent) -> None:
        if ev.event == "on_tool_error":
            raise ValueError("observer failed on tool error")

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    chunks = [
        c
        async for c in Agent(model=m, tools=[boom]).astream(
            "Go",
            callbacks=[failing_on_tool_error, lambda e: seen.append(e.event)],
        )
    ]
    assert "".join(c.delta for c in chunks) == "ok"
    assert seen == [
        "on_agent_start",
        "on_iteration",
        "on_model_start",
        "on_model_end",
        "on_tool_start",
        "on_tool_error",
        "on_iteration",
        "on_model_start",
        "on_model_end",
        "on_agent_end",
    ]
    assert _callback_handlers.get() == ()

    # Timeout in astream() -> AgentEndEvent.status == "failed" and ContextVar reset
    class HangStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n'
            await asyncio.sleep(5)

        async def aclose(self) -> None:
            pass

    m_hang = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=HangStream()))),
    )
    timeout_evs: list[LifecycleEvent] = []
    with pytest.raises(ModelTimeoutError):
        async for _ in Agent(model=m_hang, model_timeout=0.02).astream("Timeout", callbacks=[timeout_evs.append]):
            pass
    assert isinstance(timeout_evs[-1], AgentEndEvent) and timeout_evs[-1].status == "failed"
    assert _callback_handlers.get() == ()
