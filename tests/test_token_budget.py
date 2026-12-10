"""Tests for Phase 4B token estimation, accounting, and Agent context budget."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from slimstack import (
    Agent,
    ContextBudgetExceededError,
    Model,
    estimate_context_tokens,
    estimate_message_tokens,
    estimate_tool_schemas_tokens,
    run_agent,
    tool,
)
from slimstack.types import Message, ToolCall


def _mock_model(responses: list[dict[str, Any]], recorded_requests: list[dict[str, Any]] | None = None) -> Model:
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

    return Model(model_name="test-model", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


# ---------------------------------------------------------------------------
# Token Estimation & Accounting
# ---------------------------------------------------------------------------


def test_estimate_message_tokens_variants() -> None:
    plain = estimate_message_tokens(Message(role="user", content="Hello world"))
    empty = estimate_message_tokens(Message(role="user", content=""))
    none_content = estimate_message_tokens(Message(role="assistant", content=None))
    unicode_msg = estimate_message_tokens(Message(role="user", content="🚀日本語テスト"))

    assert plain > empty >= 4
    assert none_content >= 4
    assert unicode_msg > empty


def test_estimate_tool_calls_and_tool_responses() -> None:
    base_msg = Message(role="assistant", content=None)
    one_call = Message(
        role="assistant",
        content=None,
        tool_calls=(
            ToolCall(
                id="call_1",
                name="search",
                arguments={"query": "slimstack", "filters": {"tags": ["a", "b"], "limit": 10}},
            ),
        ),
    )
    two_calls = Message(
        role="assistant",
        content=None,
        tool_calls=(
            one_call.tool_calls[0],  # type: ignore[index]
            ToolCall(id="call_2", name="fetch", arguments={"url": "https://example.com"}),
        ),
    )
    tool_resp_short = Message(role="tool", content="ok", tool_call_id="call_1")
    tool_resp_long = Message(
        role="tool",
        content="detailed payload " * 20,
        tool_call_id="call_very_long_identifier_12345",
    )

    assert estimate_message_tokens(one_call) > estimate_message_tokens(base_msg)
    assert estimate_message_tokens(two_calls) > estimate_message_tokens(one_call)
    assert estimate_message_tokens(tool_resp_long) > estimate_message_tokens(tool_resp_short)


def test_estimate_tool_schemas_with_nested_defs() -> None:
    class NestedFilter(BaseModel):
        field: str
        values: list[str]

    @tool
    def query_items(flt: NestedFilter, limit: int = 5) -> str:
        """Query items with nested filter criteria."""
        return "[]"

    assert estimate_tool_schemas_tokens(None) == 0
    assert estimate_tool_schemas_tokens([]) == 0
    schema_tokens = estimate_tool_schemas_tokens([query_items.schema])
    assert schema_tokens > 20

    total = estimate_context_tokens([Message(role="user", content="hi")], [query_items.schema])
    assert total == estimate_message_tokens(Message(role="user", content="hi")) + schema_tokens


def test_estimate_serialization_edge_cases() -> None:
    circular: dict[str, Any] = {}
    circular["self"] = circular

    msg = Message(
        role="assistant",
        content=None,
        tool_calls=(ToolCall(id="c1", name="circ", arguments=circular),),
    )
    tokens = estimate_message_tokens(msg)
    assert tokens > 4


# ---------------------------------------------------------------------------
# Custom Token Counters
# ---------------------------------------------------------------------------


def test_custom_token_counter_validation_and_errors() -> None:
    msg = Message(role="user", content="hello")
    assert estimate_message_tokens(msg, token_counter=lambda m: 42) == 42
    assert estimate_message_tokens(msg, token_counter=lambda m: 0) == 0

    for bad_val in (-1, True, False, 3.5, "10"):
        with pytest.raises(ValueError, match="non-negative integer"):
            estimate_message_tokens(msg, token_counter=lambda m, v=bad_val: v)  # type: ignore[arg-type, return-value]

    def boom(_: Message) -> int:
        raise RuntimeError("counter exploded")

    with pytest.raises(RuntimeError, match="counter exploded"):
        estimate_message_tokens(msg, token_counter=boom)


# ---------------------------------------------------------------------------
# Agent Configuration
# ---------------------------------------------------------------------------


def test_agent_budget_configuration_and_validation() -> None:
    model = _mock_model([])

    default_agent = Agent(model=model)
    assert default_agent.max_context_tokens is None
    assert default_agent.reserve_output_tokens == 0
    assert default_agent.available_input_tokens is None

    bounded = Agent(model=model, max_context_tokens=1000, reserve_output_tokens=200)
    assert bounded.available_input_tokens == 800

    for bad_max in (0, -10, True):
        with pytest.raises(ValueError, match="max_context_tokens"):
            Agent(model=model, max_context_tokens=bad_max)  # type: ignore[arg-type]

    for bad_res in (-1, True):
        with pytest.raises(ValueError, match="reserve_output_tokens"):
            Agent(model=model, max_context_tokens=100, reserve_output_tokens=bad_res)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="less than max_context_tokens"):
        Agent(model=model, max_context_tokens=100, reserve_output_tokens=100)

    with pytest.raises(ValueError, match="less than max_context_tokens"):
        Agent(model=model, max_context_tokens=100, reserve_output_tokens=150)

    with pytest.raises(TypeError, match="token_counter"):
        Agent(model=model, token_counter="not-callable")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Agent Integration (run & astream) & Usage Compatibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_run_and_astream_identical_budget_overflow_and_schema_accounting() -> None:
    @tool
    def echo(text: str) -> str:
        """Echo back input text."""
        return text

    # Budget fits message alone, but adding tool schema pushes it over
    msg_only = estimate_context_tokens([Message(role="user", content="Hi")])
    with_schema = estimate_context_tokens([Message(role="user", content="Hi")], [echo.schema])
    assert with_schema > msg_only

    recorded_run: list[dict[str, Any]] = []
    recorded_stream: list[dict[str, Any]] = []

    agent_run = Agent(
        model=_mock_model([], recorded_run),
        tools=[echo],
        max_context_tokens=msg_only + 5,
        reserve_output_tokens=5,
    )
    agent_stream = Agent(
        model=_mock_model([], recorded_stream),
        tools=[echo],
        max_context_tokens=msg_only + 5,
        reserve_output_tokens=5,
    )

    with pytest.raises(ContextBudgetExceededError) as exc_run:
        await agent_run.run("Hi")
    with pytest.raises(ContextBudgetExceededError) as exc_stream:
        async for _ in agent_stream.astream("Hi"):
            pass

    assert exc_run.value.estimated_tokens == exc_stream.value.estimated_tokens == with_schema
    assert exc_run.value.available_tokens == exc_stream.value.available_tokens == msg_only
    assert recorded_run == []
    assert recorded_stream == []


@pytest.mark.asyncio
async def test_agent_recalculates_budget_after_tool_execution_in_run_and_astream() -> None:
    @tool
    def big_lookup(q: str) -> str:
        """Lookup data."""
        return "large payload " * 30

    # Turn 1 fits, Turn 2 (after big tool result) exceeds budget
    turn1_tokens = estimate_context_tokens(
        [Message(role="user", content="Go")],
        [big_lookup.schema],
    )
    budget = turn1_tokens + 20

    # Non-streaming run
    recorded_run: list[dict[str, Any]] = []
    run_responses = [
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
                                "function": {"name": "big_lookup", "arguments": '{"q": "x"}'},
                            }
                        ],
                    }
                }
            ]
        }
    ]
    agent_run = Agent(
        model=_mock_model(run_responses, recorded_run),
        tools=[big_lookup],
        max_context_tokens=budget,
    )
    with pytest.raises(ContextBudgetExceededError):
        await agent_run.run("Go")
    assert len(recorded_run) == 1

    # Streaming astream
    recorded_stream: list[dict[str, Any]] = []
    stream_responses = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "big_lookup", "arguments": '{"q": "x"}'},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
    ]
    agent_stream = Agent(
        model=_mock_model(stream_responses, recorded_stream),
        tools=[big_lookup],
        max_context_tokens=budget,
    )
    with pytest.raises(ContextBudgetExceededError):
        async for _ in agent_stream.astream("Go"):
            pass
    assert len(recorded_stream) == 1


@pytest.mark.asyncio
async def test_provider_usage_preserved_and_not_overwritten_by_estimates() -> None:
    model = _mock_model(
        [
            {
                "choices": [{"message": {"role": "assistant", "content": "Done"}}],
                "usage": {"prompt_tokens": 999, "completion_tokens": 11, "total_tokens": 1010},
            }
        ]
    )
    result = await run_agent(
        model=model,
        input_or_messages="Hi",
        max_context_tokens=500,
        reserve_output_tokens=100,
    )
    assert result.response.usage is not None
    assert result.response.usage.prompt_tokens == 999
    assert result.response.usage.completion_tokens == 11
    assert result.response.usage.total_tokens == 1010
