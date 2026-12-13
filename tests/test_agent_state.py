"""Unit tests for AgentState immutable execution state model."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from slimstack import Agent, AgentState, Model
from slimstack.types import Message, ToolCall


def test_agent_state_defaults_immutability_and_round_trip() -> None:
    default_state = AgentState()
    assert default_state.run_id
    assert default_state.status == "running"
    assert default_state.iteration == 0
    assert default_state.messages == ()
    assert default_state.turn_messages == ()
    assert default_state.pending_tool_calls == ()
    assert default_state.completed_tool_results == ()
    assert default_state.tool_executions == 0

    with pytest.raises(ValidationError):
        default_state.iteration = 1  # type: ignore[misc]

    tc1 = ToolCall(id="c1", name="search", arguments={"q": "slimstack"})
    tc2 = ToolCall(id="c2", name="fetch", arguments={"url": "https://example.com"})
    done_msg = Message(role="tool", content="ok", tool_call_id="c1")

    state = AgentState(
        run_id="run_123",
        status="running",
        iteration=2,
        messages=(Message(role="user", content="hi"),),
        turn_messages=(Message(role="user", content="hi"),),
        pending_tool_calls=(tc2,),
        completed_tool_results={"c1": done_msg},  # type: ignore[arg-type]
        tool_executions=1,
    )
    # Normalized to immutable tuple of pairs so nested state cannot be mutated
    assert isinstance(state.completed_tool_results, tuple)
    assert state.completed_tool_results == (("c1", done_msg),)

    raw_json = state.model_dump_json()
    restored = AgentState.model_validate_json(raw_json)
    assert restored == state
    assert restored.pending_tool_calls == (tc2,)
    assert restored.completed_tool_results == (("c1", done_msg),)
    assert tc1.id in dict(restored.completed_tool_results)
    assert tc2.id not in dict(restored.completed_tool_results)


def test_agent_state_pending_completed_consistency_and_duplicates() -> None:
    tc1 = ToolCall(id="c1", name="ping", arguments={})
    tc1_dup = ToolCall(id="c1", name="pong", arguments={})
    tool_msg = Message(role="tool", content="pong", tool_call_id="c1")

    # Duplicate pending IDs
    with pytest.raises(ValidationError, match="Duplicate pending tool_call_id"):
        AgentState(pending_tool_calls=(tc1, tc1_dup))

    # Overlap between pending and completed
    with pytest.raises(ValidationError, match="both pending and completed"):
        AgentState(
            pending_tool_calls=(tc1,),
            completed_tool_results={"c1": tool_msg},  # type: ignore[arg-type]
        )

    # Duplicate completed IDs
    with pytest.raises(ValidationError, match="Duplicate completed tool_call_id"):
        AgentState(completed_tool_results=(("c1", tool_msg), ("c1", tool_msg)))

    # Wrong role in completed_tool_results
    with pytest.raises(ValidationError, match="role='tool'"):
        AgentState(
            completed_tool_results={"c1": Message(role="assistant", content="bad")},  # type: ignore[arg-type]
        )

    # Mismatched tool_call_id in completed_tool_results
    with pytest.raises(ValidationError, match="does not match key"):
        AgentState(
            completed_tool_results={"c1": Message(role="tool", content="x", tool_call_id="c2")},  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"iteration": -1},
        {"iteration": True},
        {"tool_executions": -1},
        {"tool_executions": False},
        {"created_at": ""},
        {"created_at": "not-a-timestamp"},
        {"created_at": "2026-12-13T12:00:00"},  # naive
        {"updated_at": "2026-12-13T12:00:00+05:30"},  # non-UTC
        {"status": "awaiting_approval", "pending_tool_calls": ()},
        {"status": "completed", "pending_tool_calls": (ToolCall(id="c1", name="p", arguments={}),)},
    ],
)
def test_agent_state_invalid_counters_timestamps_and_status(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AgentState(**kwargs)  # type: ignore[arg-type]


def test_agent_build_agent_state_parity() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    model = Model(model_name="gpt-4o", client=client)
    agent = Agent(model=model)

    msgs = [Message(role="user", content="hello")]
    tc = ToolCall(id="c1", name="echo", arguments={"x": 1})
    s_run = agent._build_agent_state(
        run_id="r1",
        status="running",
        iteration=1,
        messages=msgs,
        turn_messages=msgs,
        pending_tool_calls=[tc],
        tool_executions=0,
    )
    s_stream = agent._build_agent_state(
        run_id="r1",
        status="running",
        iteration=1,
        messages=msgs,
        turn_messages=msgs,
        pending_tool_calls=[tc],
        tool_executions=0,
        created_at=s_run.created_at,
    )
    assert s_run.run_id == s_stream.run_id == "r1"
    assert s_run.iteration == s_stream.iteration == 1
    assert s_run.pending_tool_calls == s_stream.pending_tool_calls == (tc,)
    assert s_run.messages == s_stream.messages == tuple(msgs)
