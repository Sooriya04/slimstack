"""Comprehensive tests for Phase 6B tool lifecycle events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from slimstack import (
    Agent,
    LifecycleEvent,
    Model,
    ToolEndEvent,
    ToolErrorEvent,
    ToolStartEvent,
    tool,
)
from slimstack.events import _event_handler


@contextmanager
def _capture_events() -> Iterator[list[LifecycleEvent]]:
    events: list[LifecycleEvent] = []
    token = _event_handler.set(events.append)
    try:
        yield events
    finally:
        _event_handler.reset(token)


def _ok_json(content: str) -> dict[str, Any]:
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


def test_tool_event_models_are_frozen_and_exported() -> None:
    s = ToolStartEvent(tool_name="add", tool_call_id="c1", iteration=1, arguments={"a": 1})
    e = ToolEndEvent(tool_name="add", tool_call_id="c1", iteration=1, result="2")
    err = ToolErrorEvent(tool_name="add", tool_call_id="c1", iteration=1, error="boom")

    assert s.event == "on_tool_start"
    assert e.event == "on_tool_end"
    assert err.event == "on_tool_error"
    for obj in (s, e, err):
        with pytest.raises(ValidationError):
            obj.iteration = 99  # type: ignore[misc]


@pytest.mark.asyncio
async def test_tool_events_in_run_and_astream_multi_round() -> None:
    """Both run() and astream() emit identical tool events across multiple rounds."""
    @tool
    def add(a: int, b: int) -> int:
        return a + b

    # 1. Agent.run() across 2 tool rounds
    run_turn = 0

    def run_handler(req: httpx.Request) -> httpx.Response:
        nonlocal run_turn
        run_turn += 1
        if run_turn == 1:
            return httpx.Response(200, json=_tool_turn([("c1", "add", {"a": 1, "b": 2})]))
        if run_turn == 2:
            return httpx.Response(200, json=_tool_turn([("c2", "add", {"a": 3, "b": 4})]))
        return httpx.Response(200, json=_ok_json("7"))

    m_run = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(run_handler)))
    with _capture_events() as run_events:
        res = await Agent(model=m_run, tools=[add], max_iterations=5).run("Add")
    assert res.content == "7"

    run_tool_evs = [e for e in run_events if e.event.startswith("on_tool_")]
    assert [e.event for e in run_tool_evs] == [
        "on_tool_start",
        "on_tool_end",
        "on_tool_start",
        "on_tool_end",
    ]
    assert isinstance(run_tool_evs[0], ToolStartEvent)
    assert run_tool_evs[0].tool_call_id == "c1"
    assert run_tool_evs[0].iteration == 1
    assert run_tool_evs[0].arguments == {"a": 1, "b": 2}
    assert isinstance(run_tool_evs[1], ToolEndEvent)
    assert run_tool_evs[1].result == "3"
    assert isinstance(run_tool_evs[2], ToolStartEvent)
    assert run_tool_evs[2].tool_call_id == "c2"
    assert run_tool_evs[2].iteration == 2
    assert isinstance(run_tool_evs[3], ToolEndEvent)
    assert run_tool_evs[3].result == "7"

    # 2. Agent.astream() with 1 tool round
    stream_turn = 0

    def stream_handler(req: httpx.Request) -> httpx.Response:
        nonlocal stream_turn
        stream_turn += 1
        if stream_turn == 1:
            return httpx.Response(
                200,
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {"index": 0, "id": "s1", "function": {"name": "add", "arguments": '{"a": 10, "b": 5}'}}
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
            content=_sse_bytes([{"choices": [{"delta": {"content": "15"}, "finish_reason": "stop"}]}]),
            headers={"Content-Type": "text/event-stream"},
        )

    m_stream = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(stream_handler)))
    with _capture_events() as stream_events:
        chunks = [c async for c in Agent(model=m_stream, tools=[add]).astream("Add")]
    assert "".join(c.delta for c in chunks) == "15"
    stream_tool_evs = [e for e in stream_events if e.event.startswith("on_tool_")]
    assert [e.event for e in stream_tool_evs] == ["on_tool_start", "on_tool_end"]
    assert stream_tool_evs[0].tool_call_id == "s1"
    assert stream_tool_evs[1].result == "15"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_parallel_tool_events_preserve_identity_and_semaphore_order() -> None:
    """Concurrent calls to the same/different tools keep distinct IDs and respect semaphore."""
    first_started = asyncio.Event()
    second_done = asyncio.Event()

    @tool
    async def fetch(key: str) -> str:
        if key == "slow":
            first_started.set()
            await second_done.wait()
            return "res:slow"
        await first_started.wait()
        second_done.set()
        if key == "fail":
            raise RuntimeError("bad_key")
        return f"res:{key}"

    turn = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                json=_tool_turn(
                    [
                        ("id_slow", "fetch", {"key": "slow"}),
                        ("id_ok", "fetch", {"key": "fast"}),
                    ]
                ),
            )
        return httpx.Response(200, json=_ok_json("done"))

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with _capture_events() as events:
        res = await asyncio.wait_for(Agent(model=m, tools=[fetch]).run("Parallel"), timeout=2.0)

    assert res.content == "done"
    assert [m.tool_call_id for m in res.messages[2:4]] == ["id_slow", "id_ok"]
    assert [m.content for m in res.messages[2:4]] == ["res:slow", "res:fast"]

    tool_evs = [e for e in events if e.event.startswith("on_tool_")]
    assert len(tool_evs) == 4
    by_id = {
        "id_slow": [e for e in tool_evs if e.tool_call_id == "id_slow"],  # type: ignore[union-attr]
        "id_ok": [e for e in tool_evs if e.tool_call_id == "id_ok"],  # type: ignore[union-attr]
    }
    assert [e.event for e in by_id["id_slow"]] == ["on_tool_start", "on_tool_end"]
    assert by_id["id_slow"][1].result == "res:slow"  # type: ignore[union-attr]
    assert [e.event for e in by_id["id_ok"]] == ["on_tool_start", "on_tool_end"]
    assert by_id["id_ok"][1].result == "res:fast"  # type: ignore[union-attr]

    # Semaphore limit=1 serializes start->end before next start
    seq_turn = 0

    @tool
    async def seq(v: str) -> str:
        await asyncio.sleep(0)
        return v

    def seq_handler(req: httpx.Request) -> httpx.Response:
        nonlocal seq_turn
        seq_turn += 1
        if seq_turn == 1:
            return httpx.Response(200, json=_tool_turn([("s1", "seq", {"v": "1"}), ("s2", "seq", {"v": "2"})]))
        return httpx.Response(200, json=_ok_json("ok"))

    m_seq = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(seq_handler)))
    with _capture_events() as seq_events:
        await Agent(model=m_seq, tools=[seq], max_tool_concurrency=1).run("Seq")
    seq_tool_evs = [e for e in seq_events if e.event.startswith("on_tool_")]
    assert [e.event for e in seq_tool_evs] == [
        "on_tool_start",
        "on_tool_end",
        "on_tool_start",
        "on_tool_end",
    ]


@pytest.mark.asyncio
async def test_tool_error_events_for_validation_exception_unknown_and_cancellation() -> None:
    @tool
    async def strict(count: int) -> str:
        if count < 0:
            raise ValueError("negative count")
        return str(count)

    turn = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                json=_tool_turn(
                    [
                        ("c_bad_args", "strict", {"count": "not_an_int"}),
                        ("c_raise", "strict", {"count": -1}),
                        ("c_unknown", "missing", {}),
                    ]
                ),
            )
        return httpx.Response(200, json=_ok_json("handled"))

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with _capture_events() as events:
        res = await Agent(model=m, tools=[strict]).run("Errors")
    assert res.content == "handled"

    err_evs = [e for e in events if isinstance(e, ToolErrorEvent)]
    assert [e.tool_call_id for e in err_evs] == ["c_bad_args", "c_raise", "c_unknown"]
    assert "negative count" in err_evs[1].error
    assert "not registered" in err_evs[2].error

    # Event-handler exception propagates without swallowing
    def broken_handler(ev: LifecycleEvent) -> None:
        if isinstance(ev, ToolStartEvent):
            raise RuntimeError("tool observer boom")

    m_obs = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json=_tool_turn([("c1", "strict", {"count": 1})]))
            )
        ),
    )
    token = _event_handler.set(broken_handler)
    try:
        with pytest.raises(RuntimeError, match="tool observer boom"):
            await Agent(model=m_obs, tools=[strict]).run("Obs fail")
    finally:
        _event_handler.reset(token)

    # Cancellation during tool execution does NOT emit ToolEndEvent or ToolErrorEvent
    started = asyncio.Event()

    @tool
    async def hang() -> str:
        started.set()
        await asyncio.sleep(10)
        return "never"

    m_cancel = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json=_tool_turn([("c_hang", "hang", {})]))
            )
        ),
    )
    with _capture_events() as cancel_events:
        task = asyncio.create_task(Agent(model=m_cancel, tools=[hang]).run("Cancel"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    tool_cancel_evs = [e for e in cancel_events if e.event.startswith("on_tool_")]
    assert [e.event for e in tool_cancel_evs] == ["on_tool_start"]
