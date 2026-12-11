"""Unit and integration tests for Phase 7C OutputConfig."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from slimstack import (
    Agent,
    JsonParser,
    Model,
    OutputConfig,
    PydanticParser,
    StrParser,
)


class _UserProfile(BaseModel):
    name: str
    age: int


def test_output_config_defaults_immutability_and_modes() -> None:
    cfg = OutputConfig()
    assert cfg.mode == "auto"
    assert cfg.strict is False
    assert cfg.resolve_mode() == "text"
    assert isinstance(cfg.resolve_parser(), StrParser)
    assert cfg.to_response_format() is None

    with pytest.raises(ValidationError):
        cfg.strict = True  # type: ignore[misc]

    # Auto mode with JsonParser -> json
    cfg_json_parser = OutputConfig(parser=JsonParser())
    assert cfg_json_parser.resolve_mode() == "json"
    assert cfg_json_parser.to_response_format() == {"type": "json_object"}

    # Explicit json mode with output_type
    cfg_json_type = OutputConfig(output_type=_UserProfile, mode="json")
    assert cfg_json_type.resolve_mode() == "json"
    assert isinstance(cfg_json_type.resolve_parser(), PydanticParser)
    assert cfg_json_type.to_response_format() == {"type": "json_object"}

    # json_schema mode with strict=True
    cfg_schema = OutputConfig(
        output_type=_UserProfile,
        mode="json_schema",
        strict=True,
        schema_name="CustomProfile",
    )
    assert cfg_schema.resolve_mode() == "json_schema"
    rf = cfg_schema.to_response_format()
    expected_schema = _UserProfile.model_json_schema()
    expected_schema["additionalProperties"] = False
    assert rf == {
        "type": "json_schema",
        "json_schema": {
            "name": "CustomProfile",
            "schema": expected_schema,
            "strict": True,
        },
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"parser": JsonParser(), "output_type": _UserProfile},
        {"mode": "json_schema"},
        {"output_type": _UserProfile, "mode": "text"},
        {"strict": True},
        {"output_type": _UserProfile, "mode": "json", "strict": True},
        {"output_type": _UserProfile, "schema_name": "   "},
        {"parser": "not-a-parser"},
        {"output_type": dict},
    ],
)
def test_output_config_rejects_incompatible_settings(kwargs: dict[str, Any]) -> None:
    with pytest.raises((ValidationError, TypeError, ValueError)):
        OutputConfig(**kwargs)


def test_agent_output_config_precedence() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    model = Model(model_name="gpt-4o", client=client)

    explicit = OutputConfig(output_type=_UserProfile, mode="json_schema", strict=True)
    jp = JsonParser()

    # output_config > parser > output_type
    a1 = Agent(model=model, output_config=explicit, parser=jp, output_type=_UserProfile)
    assert a1.output_config is explicit

    a2 = Agent(model=model, parser=jp, output_type=_UserProfile)
    assert a2.output_config is not None
    assert a2.output_config.parser is jp

    a3 = Agent(model=model, output_type=_UserProfile)
    assert a3.output_config is not None
    assert a3.output_config.output_type is _UserProfile


@pytest.mark.asyncio
async def test_agent_sends_response_format_and_preserves_explicit_passthrough() -> None:
    payloads: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        payloads.append(body)
        if body.get("stream"):
            sse = 'data: {"choices": [{"delta": {"content": "{\\"name\\": \\"A\\", \\"age\\": 1}"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, content=sse.encode(), headers={"Content-Type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": '{"name": "A", "age": 1}'}}]},
        )

    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(
        model=m,
        output_config=OutputConfig(
            output_type=_UserProfile,
            mode="json_schema",
            strict=True,
        ),
    )

    await agent.run("Profile")
    async for _ in agent.astream("Profile"):
        pass

    assert payloads[0]["response_format"]["type"] == "json_schema"
    assert payloads[0]["response_format"]["json_schema"]["strict"] is True
    assert payloads[1]["response_format"]["type"] == "json_schema"

    # Explicit caller response_format pass-through is preserved
    custom_rf = {"type": "json_object"}
    await agent.run("Custom", response_format=custom_rf)
    assert payloads[2]["response_format"] == custom_rf


def test_strict_mode_sets_additional_properties_false() -> None:
    class _Nested(BaseModel):
        tag: str

    class _Outer(BaseModel):
        name: str
        nested: _Nested

    strict_rf = OutputConfig(output_type=_Outer, mode="json_schema", strict=True).to_response_format()
    assert strict_rf is not None
    schema = strict_rf["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["_Nested"]["additionalProperties"] is False

    non_strict_rf = OutputConfig(output_type=_Outer, mode="json_schema", strict=False).to_response_format()
    assert non_strict_rf is not None
    assert "additionalProperties" not in non_strict_rf["json_schema"]["schema"]
