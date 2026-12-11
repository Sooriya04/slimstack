"""Tests for bounded structured-output recovery and correction."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, Field, ValidationError

from slimstack import (
    Agent,
    AgentEndEvent,
    ConversationBufferMemory,
    LifecycleEvent,
    Model,
    OutputConfig,
    OutputCorrectionEvent,
    OutputParseError,
    OutputValidationError,
    RetryPolicy,
    tool,
)


class _Profile(BaseModel):
    name: str
    age: int = Field(ge=0)


def test_output_config_max_retries_validation() -> None:
    assert OutputConfig().max_retries == 0
    assert OutputConfig(max_retries=2).max_retries == 2
    for bad in (-1, True, False):
        with pytest.raises(ValidationError):
            OutputConfig(max_retries=bad)


@pytest.mark.asyncio
async def test_max_retries_zero_disables_correction() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "not json"}}]},
        )

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(
        model=m,
        output_config=OutputConfig(output_type=_Profile, max_retries=0),
    )

    with pytest.raises(OutputParseError) as exc_info:
        await agent.run("Profile")
    assert exc_info.value.raw_output == "not json"
    assert exc_info.value.original_error is None
    assert calls == 1


@pytest.mark.asyncio
async def test_parse_and_validation_recovery_without_reexecuting_tools() -> None:
    """Bounded correction recovers from JSON parse and Pydantic validation errors without re-running tools."""
    tool_runs = 0

    @tool
    def lookup_age(user: str) -> int:
        nonlocal tool_runs
        tool_runs += 1
        return 30

    seen_payloads: list[dict[str, Any]] = []
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        if calls == 1:
            # Turn 1: tool call
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "lookup_age", "arguments": '{"user": "Ada"}'},
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        if calls == 2:
            # Turn 2 initial response: malformed JSON
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "{bad json"}}]},
            )
        if calls == 3:
            # Correction attempt 1: valid JSON, fails Pydantic validation (age < 0)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": '{"name": "Ada", "age": -5}'}}]},
            )
        # Correction attempt 2: valid
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": '{"name": "Ada", "age": 30}'}}]},
        )

    events: list[LifecycleEvent] = []
    mem = ConversationBufferMemory()
    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(
        model=m,
        tools=[lookup_age],
        memory=mem,
        output_config=OutputConfig(output_type=_Profile, max_retries=2),
        callbacks=[events.append],
    )

    res = await agent.run("Get Ada")
    assert res.parsed_output == _Profile(name="Ada", age=30)
    assert res.output_corrections == 2
    assert tool_runs == 1  # tool NEVER re-executed during output correction
    assert calls == 4

    # Correction requests have tools omitted and include prior invalid output + error
    assert "tools" not in seen_payloads[2]
    assert "{bad json" in seen_payloads[2]["messages"][-1]["content"]
    assert "tools" not in seen_payloads[3]
    assert '{"name": "Ada", "age": -5}' in seen_payloads[3]["messages"][-1]["content"]

    corr_events = [e for e in events if isinstance(e, OutputCorrectionEvent)]
    assert len(corr_events) == 2
    assert corr_events[0].attempt == 1 and corr_events[0].succeeded is False
    assert corr_events[1].attempt == 2 and corr_events[1].succeeded is True

    # Memory stores clean final response, not intermediate invalid attempts
    stored = await mem.get_messages()
    assert stored[-1].content == '{"name": "Ada", "age": 30}'


@pytest.mark.asyncio
async def test_correction_exhaustion_preserves_original_and_final_errors() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "raw_bad_1"}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": '{"name": "Ada", "age": -1}'}}]},
        )

    events: list[LifecycleEvent] = []
    mem = ConversationBufferMemory()
    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(
        model=m,
        memory=mem,
        output_config=OutputConfig(output_type=_Profile, max_retries=1),
        callbacks=[events.append],
    )

    with pytest.raises(OutputValidationError) as exc_info:
        await agent.run("Profile")

    assert exc_info.value.raw_output == '{"name": "Ada", "age": -1}'
    assert isinstance(exc_info.value.original_error, OutputParseError)
    assert exc_info.value.original_error.raw_output == "raw_bad_1"
    assert await mem.get_messages() == []
    assert isinstance(events[-1], AgentEndEvent) and events[-1].status == "failed"


@pytest.mark.asyncio
async def test_output_correction_distinct_from_model_retry_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient HTTP 503 retries at Model layer do not consume OutputConfig.max_retries."""
    async def fast_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="busy")
        if calls == 2:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "not json"}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": '{"name": "Bob", "age": 22}'}}]},
        )

    m = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=RetryPolicy(max_attempts=2, initial_delay=0.01, max_delay=0.1, jitter=0.0),
    )
    agent = Agent(
        model=m,
        output_config=OutputConfig(output_type=_Profile, max_retries=1),
    )
    res = await agent.run("Profile")
    assert res.parsed_output == _Profile(name="Bob", age=22)
    assert res.output_corrections == 1
    assert calls == 3


@pytest.mark.asyncio
async def test_output_correction_respects_max_context_tokens_trimming() -> None:
    """Output-correction retries must trim correction_history via _prepare_context."""
    from slimstack.types import Message

    seen_payloads: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(req.read()))
        if len(seen_payloads) == 1:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "not json"}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": '{"name": "Ada", "age": 30}'}}]},
        )

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(
        model=m,
        output_config=OutputConfig(output_type=_Profile, max_retries=1),
        max_context_tokens=30,
        token_counter=lambda _: 10,
    )
    history = [
        Message(role="system", content="Sys"),
        Message(role="user", content="Old Q"),
        Message(role="assistant", content="Old A"),
        Message(role="user", content="Current Q"),
    ]
    res = await agent.run(history)

    assert res.parsed_output == _Profile(name="Ada", age=30)
    assert res.output_corrections == 1
    assert len(seen_payloads) == 2
    # Correction request must fit within 30 tokens (<= 3 messages @ 10 tokens each)
    corr_msgs = seen_payloads[1]["messages"]
    assert len(corr_msgs) <= 3
    assert corr_msgs[0] == {"role": "system", "content": "Sys"}
    assert "not json" in corr_msgs[-1]["content"]
    assert all(msg["content"] not in ("Old Q", "Old A") for msg in corr_msgs)
