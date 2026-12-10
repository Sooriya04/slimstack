"""Tests for Phase 4C context reduction, atomic tool-call grouping, and Agent integration."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from slimstack import (
    Agent,
    ContextBudgetExceededError,
    Model,
    estimate_context_tokens,
    reduce_context,
    tool,
)
from slimstack.types import Message, ToolCall


def _mock_model(
    responses: list[dict[str, Any]],
    recorded_requests: list[dict[str, Any]] | None = None,
) -> Model:
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read())
        if recorded_requests is not None:
            recorded_requests.append(body)
        payload = next(it)
        if body.get("stream"):
            sse = f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n".encode()
            return httpx.Response(200, content=sse)
        return httpx.Response(200, json=payload)

    return Model(
        model_name="test-model",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


# ---------------------------------------------------------------------------
# A. Basic Reduction
# ---------------------------------------------------------------------------


def test_reduce_context_within_budget_returns_unchanged() -> None:
    msgs = [
        Message(role="system", content="Sys"),
        Message(role="user", content="Hi"),
    ]
    total = estimate_context_tokens(msgs)
    reduced = reduce_context(msgs, max_context_tokens=total)
    assert reduced == msgs
    assert reduced is not msgs


def test_reduce_context_evicts_oldest_until_fitting() -> None:
    msgs = [
        Message(role="user", content="old 1"),
        Message(role="assistant", content="old reply 1"),
        Message(role="user", content="old 2"),
        Message(role="assistant", content="old reply 2"),
        Message(role="user", content="current question"),
    ]
    # Use deterministic 10 tokens per message so budget=30 keeps last 3 messages
    reduced = reduce_context(
        msgs,
        max_context_tokens=30,
        token_counter=lambda _: 10,
    )
    assert [m.content for m in reduced] == ["old 2", "old reply 2", "current question"]


def test_reduce_context_oversized_pinned_raises() -> None:
    msgs = [
        Message(role="system", content="Sys"),
        Message(role="user", content="Current"),
    ]
    with pytest.raises(ContextBudgetExceededError) as exc_info:
        reduce_context(msgs, max_context_tokens=15, token_counter=lambda _: 10)
    assert exc_info.value.estimated_tokens == 20
    assert exc_info.value.available_tokens == 15


# ---------------------------------------------------------------------------
# B. System Message Preservation
# ---------------------------------------------------------------------------


def test_multiple_leading_system_messages_preserved_in_order() -> None:
    msgs = [
        Message(role="system", content="Sys 1"),
        Message(role="system", content="Sys 2"),
        Message(role="user", content="Old user"),
        Message(role="assistant", content="Old assistant"),
        Message(role="user", content="Latest user"),
    ]
    reduced = reduce_context(
        msgs,
        max_context_tokens=30,
        token_counter=lambda _: 10,
    )
    assert [(m.role, m.content) for m in reduced] == [
        ("system", "Sys 1"),
        ("system", "Sys 2"),
        ("user", "Latest user"),
    ]


def test_pinned_system_context_exceeding_budget_raises() -> None:
    msgs = [
        Message(role="system", content="Sys 1"),
        Message(role="system", content="Sys 2"),
        Message(role="user", content="Latest"),
    ]
    with pytest.raises(ContextBudgetExceededError):
        reduce_context(msgs, max_context_tokens=20, token_counter=lambda _: 10)


# ---------------------------------------------------------------------------
# C. Current Turn Preservation
# ---------------------------------------------------------------------------


def test_current_turn_with_tool_interactions_pinned() -> None:
    msgs = [
        Message(role="user", content="Old turn"),
        Message(role="assistant", content="Old reply"),
        Message(role="user", content="Current turn"),
        Message(
            role="assistant",
            content=None,
            tool_calls=(ToolCall(id="c1", name="fn", arguments={"x": 1}),),
        ),
        Message(role="tool", content="res1", tool_call_id="c1"),
    ]
    reduced = reduce_context(
        msgs,
        max_context_tokens=30,
        token_counter=lambda _: 10,
    )
    assert len(reduced) == 3
    assert reduced[0].content == "Current turn"
    assert reduced[1].tool_calls is not None
    assert reduced[2].tool_call_id == "c1"


# ---------------------------------------------------------------------------
# D. Tool-Call Integrity (Atomic Grouping & Validation)
# ---------------------------------------------------------------------------


def test_atomic_tool_call_group_evicted_together() -> None:
    msgs = [
        Message(role="system", content="Sys"),
        Message(role="user", content="Turn 1"),
        Message(
            role="assistant",
            content=None,
            tool_calls=(
                ToolCall(id="c1", name="t1", arguments={}),
                ToolCall(id="c2", name="t2", arguments={}),
            ),
        ),
        Message(role="tool", content="out1", tool_call_id="c1"),
        Message(role="tool", content="out2", tool_call_id="c2"),
        Message(role="assistant", content="Done 1"),
        Message(role="user", content="Turn 2"),
    ]
    # Total 7 messages @ 10 tokens = 70. Budget = 40 ->
    # 1) Evict "Turn 1" (60)
    # 2) Evict entire 3-msg tool-call group [assistant(c1,c2), tool(c1), tool(c2)] atomically (30 <= 40)!
    reduced = reduce_context(
        msgs,
        max_context_tokens=40,
        token_counter=lambda _: 10,
    )
    assert [(m.role, m.content) for m in reduced] == [
        ("system", "Sys"),
        ("assistant", "Done 1"),
        ("user", "Turn 2"),
    ]


def test_multiple_historical_tool_call_groups() -> None:
    msgs = [
        Message(
            role="assistant",
            content=None,
            tool_calls=(ToolCall(id="g1", name="f", arguments={}),),
        ),
        Message(role="tool", content="r1", tool_call_id="g1"),
        Message(
            role="assistant",
            content=None,
            tool_calls=(ToolCall(id="g2", name="f", arguments={}),),
        ),
        Message(role="tool", content="r2", tool_call_id="g2"),
        Message(role="user", content="Now"),
    ]
    # 5 msgs @ 10 = 50; budget=30 evicts group g1 (2 msgs), keeps g2 + Now (3 msgs = 30)
    reduced = reduce_context(msgs, max_context_tokens=30, token_counter=lambda _: 10)
    assert len(reduced) == 3
    assert reduced[0].tool_calls is not None
    assert reduced[0].tool_calls[0].id == "g2"
    assert reduced[1].tool_call_id == "g2"
    assert reduced[2].content == "Now"


def test_malformed_and_incomplete_tool_call_history_rejected() -> None:
    # 1. Orphaned tool response
    with pytest.raises(ValueError, match="Orphaned tool response"):
        reduce_context(
            [Message(role="tool", content="orphan", tool_call_id="c1")],
            max_context_tokens=100,
        )

    # 2. Unknown tool_call_id in group
    with pytest.raises(ValueError, match="unknown tool_call_id"):
        reduce_context(
            [
                Message(
                    role="assistant",
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="fn", arguments={}),),
                ),
                Message(role="tool", content="wrong", tool_call_id="c999"),
            ],
            max_context_tokens=100,
        )

    # 3. Duplicate tool response
    with pytest.raises(ValueError, match="Duplicate tool response"):
        reduce_context(
            [
                Message(
                    role="assistant",
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="fn", arguments={}),),
                ),
                Message(role="tool", content="r1", tool_call_id="c1"),
                Message(role="tool", content="r2", tool_call_id="c1"),
            ],
            max_context_tokens=100,
        )

    # 4. Incomplete tool-call group
    with pytest.raises(ValueError, match="Incomplete tool-call group"):
        reduce_context(
            [
                Message(
                    role="assistant",
                    content=None,
                    tool_calls=(
                        ToolCall(id="c1", name="fn", arguments={}),
                        ToolCall(id="c2", name="fn", arguments={}),
                    ),
                ),
                Message(role="tool", content="r1", tool_call_id="c1"),
            ],
            max_context_tokens=100,
        )


# ---------------------------------------------------------------------------
# E. Token Accounting & Edge Cases
# ---------------------------------------------------------------------------


def test_tool_schema_overhead_unicode_and_none_content_in_reduction() -> None:
    @tool
    def lookup(query: str) -> str:
        """Search documentation."""
        return query

    msgs = [
        Message(role="user", content="🚀 日本語"),
        Message(role="assistant", content=None),
        Message(role="user", content="Final"),
    ]
    schema_tokens = estimate_context_tokens([], [lookup.schema])
    # Budget allows schema + 2 messages (2 * 5 = 10) but not all 3 (15)
    reduced = reduce_context(
        msgs,
        max_context_tokens=schema_tokens + 10,
        tools=[lookup.schema],
        token_counter=lambda _: 5,
    )
    assert [(m.role, m.content) for m in reduced] == [
        ("assistant", None),
        ("user", "Final"),
    ]


# ---------------------------------------------------------------------------
# F. Agent Integration (run & astream)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_run_and_astream_identical_reduction_and_caller_isolation() -> None:
    caller_history = [
        Message(role="system", content="Sys"),
        Message(role="user", content="Old Q1"),
        Message(role="assistant", content="Old A1"),
        Message(role="user", content="Current Q2"),
    ]
    snapshot = list(caller_history)

    recorded_run: list[dict[str, Any]] = []
    recorded_stream: list[dict[str, Any]] = []

    agent_run = Agent(
        model=_mock_model(
            [{"choices": [{"message": {"role": "assistant", "content": "Ans"}}]}],
            recorded_run,
        ),
        max_context_tokens=20,
        token_counter=lambda _: 10,
    )
    agent_stream = Agent(
        model=_mock_model(
            [{"choices": [{"delta": {"content": "Ans"}, "finish_reason": "stop"}]}],
            recorded_stream,
        ),
        max_context_tokens=20,
        token_counter=lambda _: 10,
    )

    res = await agent_run.run(caller_history)
    chunks = [c.delta async for c in agent_stream.astream(caller_history)]

    assert res.content == "Ans"
    assert "".join(chunks) == "Ans"
    assert caller_history == snapshot
    assert recorded_run[0]["messages"] == recorded_stream[0]["messages"] == [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Current Q2"},
    ]


@pytest.mark.asyncio
async def test_agent_reduces_history_after_tool_execution() -> None:
    @tool
    def fetch_data(k: str) -> str:
        """Fetch key."""
        return "value"

    history = [
        Message(role="system", content="Sys"),
        Message(role="user", content="Old Q"),
        Message(role="assistant", content="Old A"),
        Message(role="user", content="Fetch k"),
    ]
    schema_tokens = estimate_context_tokens([], [fetch_data.schema])
    # Budget fits: Sys + Fetch k + Turn1 assistant(tc) + tool(res) = 4 * 10 = 40 + schema_tokens
    # On Turn 1: 4 msgs + schema fits (40 <= 40).
    # On Turn 2: 6 msgs (60) > 40, so Old Q and Old A are evicted, leaving 4 msgs (40 <= 40)!
    budget = schema_tokens + 40

    recorded_run: list[dict[str, Any]] = []
    run_agent = Agent(
        model=_mock_model(
            [
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "fetch_data", "arguments": '{"k":"x"}'},
                                    }
                                ],
                            }
                        }
                    ]
                },
                {"choices": [{"message": {"role": "assistant", "content": "Done"}}]},
            ],
            recorded_run,
        ),
        tools=[fetch_data],
        max_context_tokens=budget,
        token_counter=lambda _: 10,
    )

    res = await run_agent.run(history)
    assert res.content == "Done"
    assert len(recorded_run) == 2
    assert [m["content"] for m in recorded_run[1]["messages"]] == [
        "Sys",
        "Fetch k",
        None,
        "value",
    ]
