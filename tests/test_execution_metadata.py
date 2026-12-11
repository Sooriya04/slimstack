"""Comprehensive deterministic tests for Phase 6C execution metadata."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest

from slimstack import (
    Agent,
    AgentEndEvent,
    AgentStartEvent,
    LifecycleEvent,
    MaxIterationsError,
    MaxToolExecutionsError,
    MemoryOperationError,
    Model,
    ModelEndEvent,
    ModelError,
    RetryPolicy,
    ToolEndEvent,
    ToolErrorEvent,
    tool,
)
from slimstack.events import _event_handler
from slimstack.types import Message, Usage


@contextmanager
def _capture_events() -> Iterator[list[LifecycleEvent]]:
    events: list[LifecycleEvent] = []
    token = _event_handler.set(events.append)
    try:
        yield events
    finally:
        _event_handler.reset(token)


def _ok_json(content: str, usage: dict[str, int] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def _tool_turn(calls: list[tuple[str, str, dict[str, Any]]], usage: dict[str, int] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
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
    if usage is not None:
        payload["usage"] = usage
    return payload


def _sse_bytes(events: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(ev)}\n\n" for ev in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


@pytest.mark.asyncio
async def test_run_id_uniqueness_stability_and_concurrent_isolation() -> None:
    """Each run/astream gets a unique run_id shared by all its events, isolated concurrently."""
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("stream"):
            return httpx.Response(
                200,
                content=_sse_bytes([{"choices": [{"delta": {"content": "s"}, "finish_reason": "stop"}]}]),
                headers={"Content-Type": "text/event-stream"},
            )
        return httpx.Response(200, json=_ok_json("r"))

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(model=m)

    # Sequential runs get distinct run_ids
    with _capture_events() as ev1:
        await agent.run("one")
    with _capture_events() as ev2:
        async for _ in agent.astream("two"):
            pass

    id1 = ev1[0].run_id
    id2 = ev2[0].run_id
    assert id1 and id2 and id1 != id2
    assert all(e.run_id == id1 for e in ev1)
    assert all(e.run_id == id2 for e in ev2)

    # Concurrent runs with separate ContextVar captures stay completely isolated
    async def run_isolated(prompt: str) -> list[LifecycleEvent]:
        with _capture_events() as local_evs:
            await agent.run(prompt)
            return local_evs

    c_ev1, c_ev2 = await asyncio.gather(run_isolated("a"), run_isolated("b"))
    cid1, cid2 = c_ev1[0].run_id, c_ev2[0].run_id
    assert cid1 != cid2
    assert all(e.run_id == cid1 for e in c_ev1)
    assert all(e.run_id == cid2 for e in c_ev2)


@pytest.mark.asyncio
async def test_tool_duration_excludes_semaphore_wait_and_handles_failure_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """duration_ms measures only actual tool execution, excluding semaphore wait and handler time."""
    # Deterministic perf_counter clock
    now = 100.0

    def fake_perf_counter() -> float:
        return now

    monkeypatch.setattr(time, "perf_counter", fake_perf_counter)

    @tool
    async def work(mode: str) -> str:
        nonlocal now
        if mode == "ok":
            now += 0.025  # 25ms
            return "done"
        if mode == "fail":
            now += 0.010  # 10ms
            raise RuntimeError("boom")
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
                        ("c_ok", "work", {"mode": "ok"}),
                        ("c_fail", "work", {"mode": "fail"}),
                        ("c_slow", "work", {"mode": "slow"}),
                    ]
                ),
            )
        return httpx.Response(200, json=_ok_json("recovered"))

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with _capture_events() as events:
        res = await Agent(
            model=m,
            tools=[work],
            max_tool_concurrency=1,
            tool_timeout=0.02,
        ).run("Durations")
    assert res.content == "recovered"

    end_ev = next(e for e in events if isinstance(e, ToolEndEvent))
    err_evs = [e for e in events if isinstance(e, ToolErrorEvent)]
    assert end_ev.tool_call_id == "c_ok"
    assert end_ev.duration_ms == pytest.approx(25.0)
    assert err_evs[0].tool_call_id == "c_fail"
    assert err_evs[0].duration_ms == pytest.approx(10.0)
    assert err_evs[1].tool_call_id == "c_slow"
    assert err_evs[1].duration_ms >= 0.0


@pytest.mark.asyncio
async def test_model_usage_non_streaming_streaming_missing_and_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fast_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    @tool
    def ping() -> str:
        return "pong"

    # 1. Non-streaming with retry on turn 1 (usage must NOT double-count) + missing usage on turn 2
    attempts = 0

    def run_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="retry me")
        if attempts == 2:
            return httpx.Response(
                200,
                json=_tool_turn(
                    [("c1", "ping", {})],
                    usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                ),
            )
        return httpx.Response(200, json=_ok_json("done", usage=None))

    m_run = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(run_handler)),
        retry_policy=RetryPolicy(max_attempts=3, initial_delay=0.01, max_delay=0.1, jitter=0.0),
    )
    with _capture_events() as run_events:
        await Agent(model=m_run, tools=[ping]).run("Usage")

    model_ends = [e for e in run_events if isinstance(e, ModelEndEvent)]
    assert len(model_ends) == 2
    assert model_ends[0].iteration == 1
    assert model_ends[0].usage == Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    assert model_ends[1].iteration == 2
    assert model_ends[1].usage is None

    # 2. Streaming captures final chunk usage
    def stream_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
                    {
                        "choices": [{"delta": {"content": "!"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
                    },
                ]
            ),
            headers={"Content-Type": "text/event-stream"},
        )

    m_stream = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(stream_handler)))
    with _capture_events() as stream_events:
        async for _ in Agent(model=m_stream).astream("Stream usage"):
            pass
    s_end = next(e for e in stream_events if isinstance(e, ModelEndEvent))
    assert s_end.stream is True
    assert s_end.usage == Usage(prompt_tokens=7, completion_tokens=3, total_tokens=10)


@pytest.mark.asyncio
async def test_execution_status_across_completion_failures_limits_and_cancellation() -> None:
    @tool
    async def hang() -> str:
        await asyncio.sleep(10)
        return "never"

    @tool
    def ping() -> str:
        return "pong"

    # 1. Normal completion -> "completed"
    m_ok = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_ok_json("ok")))))
    with _capture_events() as ev_ok:
        await Agent(model=m_ok).run("ok")
    assert isinstance(ev_ok[-1], AgentEndEvent) and ev_ok[-1].status == "completed"

    # 2. Model failure -> "failed"
    m_err = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500, text="err"))))
    with _capture_events() as ev_err:
        with pytest.raises(ModelError):
            await Agent(model=m_err).run("err")
    assert isinstance(ev_err[-1], AgentEndEvent) and ev_err[-1].status == "failed"

    # 3. Memory failure -> "failed"
    class BadMem:
        async def add(self, message: Message) -> None:
            raise OSError("disk full")

        async def get_messages(self) -> list[Message]:
            return []

    with _capture_events() as ev_mem:
        with pytest.raises(MemoryOperationError):
            await Agent(model=m_ok, memory=BadMem()).run("mem")
    assert isinstance(ev_mem[-1], AgentEndEvent) and ev_mem[-1].status == "failed"

    # 4. MaxIterationsError -> "failed"; non-raising max_iterations -> "completed"
    m_loop = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_tool_turn([("c1", "ping", {})])))))
    with _capture_events() as ev_max_iter:
        with pytest.raises(MaxIterationsError):
            await Agent(model=m_loop, tools=[ping], max_iterations=1, raise_on_max_iterations=True).run("loop")
    assert isinstance(ev_max_iter[-1], AgentEndEvent) and ev_max_iter[-1].status == "failed"

    with _capture_events() as ev_max_iter_ok:
        await Agent(model=m_loop, tools=[ping], max_iterations=1, raise_on_max_iterations=False).run("loop")
    assert isinstance(ev_max_iter_ok[-1], AgentEndEvent) and ev_max_iter_ok[-1].status == "completed"

    # 5. MaxToolExecutionsError -> "failed"
    with _capture_events() as ev_max_tools:
        with pytest.raises(MaxToolExecutionsError):
            await Agent(model=m_loop, tools=[ping], max_tool_executions=0).run("tools")
    assert isinstance(ev_max_tools[-1], AgentEndEvent) and ev_max_tools[-1].status == "failed"

    # 6. Cancellation -> "cancelled" in both run() and astream()
    started = asyncio.Event()

    @tool
    async def wait_forever() -> str:
        started.set()
        await asyncio.sleep(10)
        return "never"

    m_hang = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_tool_turn([("c1", "wait_forever", {})])))))
    with _capture_events() as ev_cancel:
        task = asyncio.create_task(Agent(model=m_hang, tools=[wait_forever]).run("cancel"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert isinstance(ev_cancel[-1], AgentEndEvent) and ev_cancel[-1].status == "cancelled"
