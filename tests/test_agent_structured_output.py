"""End-to-end integration tests for Agent structured output."""

from __future__ import annotations

import asyncio
import json
import xml.etree.ElementTree as ET
from enum import Enum
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from slimstack import (
    Agent,
    AgentEndEvent,
    CsvParser,
    EnumParser,
    LifecycleEvent,
    ListParser,
    Model,
    ModelEndEvent,
    OutputConfig,
    OutputParseError,
    RetryPolicy,
    XmlParser,
    run_agent,
    tool,
)
from slimstack.types import Usage


class _Summary(BaseModel):
    topic: str
    points: list[str]


class _Priority(Enum):
    LOW = "low"
    HIGH = "high"


def _tool_turn(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
    }


@pytest.mark.asyncio
async def test_agent_output_type_with_tools_callbacks_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent parses only final response into Pydantic model while preserving raw response and metadata."""
    async def fast_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    @tool
    def fetch_notes(topic: str) -> str:
        # Plain text tool output — must NOT go through structured output parser
        return f"raw unstructured notes about {topic}"

    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json=_tool_turn("c1", "fetch_notes", {"topic": "slimstack"}))
        if calls == 2:
            return httpx.Response(503, text="transient")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"topic": "slimstack", "points": ["fast", "typed"]}',
                        }
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
            },
        )

    events: list[LifecycleEvent] = []
    m = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=RetryPolicy(max_attempts=2, initial_delay=0.01, max_delay=0.1, jitter=0.0),
    )

    res = await run_agent(
        m,
        "Summarize slimstack",
        tools=[fetch_notes],
        output_type=_Summary,
        callbacks=[events.append],
    )

    assert res.parsed_output == _Summary(topic="slimstack", points=["fast", "typed"])
    assert res.content == '{"topic": "slimstack", "points": ["fast", "typed"]}'
    assert res.iterations == 2
    assert res.tool_executions == 1
    assert res.output_corrections == 0
    assert [e.event for e in events] == [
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
    model_ends = [e for e in events if isinstance(e, ModelEndEvent)]
    assert model_ends[1].usage == Usage(prompt_tokens=8, completion_tokens=4, total_tokens=12)
    assert isinstance(events[-1], AgentEndEvent) and events[-1].status == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parser", "raw_text", "expected"),
    [
        (ListParser(), "- one\n- two", ["one", "two"]),
        (CsvParser(), "k,v\na,1\nb,2", [{"k": "a", "v": "1"}, {"k": "b", "v": "2"}]),
        (EnumParser(_Priority), "high", _Priority.HIGH),
    ],
)
async def test_agent_with_collection_and_primitive_parsers(
    parser: Any, raw_text: str, expected: Any
) -> None:
    m = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": raw_text}}]},
                )
            )
        ),
    )
    res = await Agent(model=m, parser=parser).run("Parse")
    assert res.parsed_output == expected
    assert res.content == raw_text


@pytest.mark.asyncio
async def test_agent_xml_parser_and_default_unconfigured_behavior() -> None:
    # XmlParser integration
    m_xml = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": "<ok>yes</ok>"}}]},
                )
            )
        ),
    )
    res_xml = await Agent(model=m_xml, parser=XmlParser(root_tag="ok")).run("XML")
    assert isinstance(res_xml.parsed_output, ET.Element)
    assert res_xml.parsed_output.text == "yes"

    # Unconfigured Agent leaves parsed_output=None
    m_plain = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": "plain text"}}]},
                )
            )
        ),
    )
    res_plain = await Agent(model=m_plain).run("Plain")
    assert res_plain.parsed_output is None
    assert res_plain.content == "plain text"

    # Dedicated OutputParseError on invalid output
    m_bad = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": "not json"}}]},
                )
            )
        ),
    )
    with pytest.raises(OutputParseError):
        await Agent(model=m_bad, output_config=OutputConfig(output_type=_Summary)).run("Fail")
