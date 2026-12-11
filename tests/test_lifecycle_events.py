"""Comprehensive tests for Phase 6A Agent lifecycle events."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from slimstack import (
    Agent,
    AgentEndEvent,
    AgentStartEvent,
    IterationEvent,
    LifecycleEvent,
    MaxIterationsError,
    MaxToolExecutionsError,
    Model,
    ModelEndEvent,
    ModelError,
    ModelStartEvent,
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


def _sse_bytes(events: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(ev)}\n\n" for ev in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_lifecycle_event_models_are_frozen_and_exported() -> None:
    ev = AgentStartEvent(model="gpt-4o", max_iterations=5)
    assert ev.event == "on_agent_start"
    with pytest.raises(ValidationError):
        ev.model = "other"  # type: ignore[misc]


@pytest.mark.asyncio
async def test_run_and_astream_multi_iteration_lifecycle_parity() -> None:
    """run() and astream() emit identical ordered lifecycle events across multiple iterations."""
    @tool
    def echo(x: str) -> str:
        return f"echo:{x}"

    # 1. Agent.run() across 2 iterations
    run_turn = 0

    def run_handler(req: httpx.Request) -> httpx.Response:
        nonlocal run_turn
        run_turn += 1
        if run_turn == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "c1", "type": "function", "function": {"name": "echo", "arguments": '{"x": "hi"}'}}
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(200, json=_ok_json("done"))

    m_run = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(run_handler)))
    with _capture_events() as run_events:
        res = await Agent(model=m_run, tools=[echo], max_iterations=5).run("Go")
    assert res.content == "done"

    assert [e.event for e in run_events] == [
        "on_agent_start",
        "on_iteration",
        "on_model_start",
        "on_model_end",
        "on_tool_start",
        "on_tool_end",
        "on_iteration",
        "on_model_start",
        "on_model_end",
        "on_agent_end",
    ]
    assert isinstance(run_events[0], AgentStartEvent)
    assert run_events[0].model == "gpt-4o"
    assert run_events[0].max_iterations == 5
    assert isinstance(run_events[1], IterationEvent) and run_events[1].iteration == 1
    assert isinstance(run_events[2], ModelStartEvent) and run_events[2].stream is False and run_events[2].message_count == 1
    assert isinstance(run_events[3], ModelEndEvent) and run_events[3].stream is False
    assert isinstance(run_events[6], IterationEvent) and run_events[6].iteration == 2
    assert isinstance(run_events[7], ModelStartEvent) and run_events[7].message_count == 3
    assert isinstance(run_events[9], AgentEndEvent) and run_events[9].iterations == 2

    # 2. Agent.astream() across 2 iterations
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
                                            {"index": 0, "id": "c1", "function": {"name": "echo", "arguments": '{"x": "hi"}'}}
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
            content=_sse_bytes([{"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]}]),
            headers={"Content-Type": "text/event-stream"},
        )

    m_stream = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(stream_handler)))
    with _capture_events() as stream_events:
        chunks = [c async for c in Agent(model=m_stream, tools=[echo], max_iterations=5).astream("Go")]
    assert "".join(c.delta for c in chunks) == "done"

    assert [e.event for e in stream_events] == [e.event for e in run_events]
    assert isinstance(stream_events[2], ModelStartEvent) and stream_events[2].stream is True
    assert isinstance(stream_events[3], ModelEndEvent) and stream_events[3].stream is True
    assert isinstance(stream_events[9], AgentEndEvent) and stream_events[9].iterations == 2


@pytest.mark.asyncio
async def test_lifecycle_events_on_model_failure_and_early_termination() -> None:
    # 1. Model failure -> on_model_end does NOT fire, on_agent_end fires once
    m_fail = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(500, text="boom"))),
    )
    with _capture_events() as fail_events:
        with pytest.raises(ModelError):
            await Agent(model=m_fail).run("Fail")

    assert [e.event for e in fail_events] == [
        "on_agent_start",
        "on_iteration",
        "on_model_start",
        "on_agent_end",
    ]
    assert isinstance(fail_events[-1], AgentEndEvent) and fail_events[-1].iterations == 1

    # 2. Early termination (MaxToolExecutionsError) -> on_agent_end fires once
    @tool
    def ping() -> str:
        return "pong"

    m_tool = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}
                                    ],
                                }
                            }
                        ]
                    },
                )
            )
        ),
    )
    with _capture_events() as term_events:
        with pytest.raises(MaxToolExecutionsError):
            await Agent(model=m_tool, tools=[ping], max_tool_executions=0).run("Stop")

    assert [e.event for e in term_events] == [
        "on_agent_start",
        "on_iteration",
        "on_model_start",
        "on_model_end",
        "on_agent_end",
    ]

    # 3. MaxIterationsError in astream() -> on_agent_end fires once
    def sse_tool(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "c1", "function": {"name": "ping", "arguments": "{}"}}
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

    m_sse = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(sse_tool)))
    with _capture_events() as max_iter_events:
        with pytest.raises(MaxIterationsError):
            async for _ in Agent(model=m_sse, tools=[ping], max_iterations=1, raise_on_max_iterations=True).astream("Loop"):
                pass

    assert [e.event for e in max_iter_events] == [
        "on_agent_start",
        "on_iteration",
        "on_model_start",
        "on_model_end",
        "on_tool_start",
        "on_tool_end",
        "on_agent_end",
    ]


@pytest.mark.asyncio
async def test_lifecycle_handler_error_propagates_without_swallowing() -> None:
    m = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json("ok")))),
    )

    def broken_handler(ev: LifecycleEvent) -> None:
        if isinstance(ev, ModelStartEvent):
            raise RuntimeError("observer failed")

    token = _event_handler.set(broken_handler)
    try:
        with pytest.raises(RuntimeError, match="observer failed"):
            await Agent(model=m).run("Hi")
    finally:
        _event_handler.reset(token)
