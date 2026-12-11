"""Unified structured-output configuration for SlimStack."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from slimstack.parsers.base import OutputParser
from slimstack.parsers.json import JsonParser
from slimstack.parsers.pydantic import PydanticParser
from slimstack.parsers.string import StrParser

OutputMode = Literal["auto", "text", "json", "json_schema"]


class OutputConfig(BaseModel):
    """Immutable configuration for structured model output and response parsing."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    parser: Any | None = None
    output_type: type[BaseModel] | None = None
    mode: OutputMode = "auto"
    strict: bool = False
    schema_name: str | None = None
    max_retries: int = Field(default=0, ge=0)

    @field_validator("max_retries", mode="before")
    @classmethod
    def _reject_bool_max_retries(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("max_retries must be an integer, not bool.")
        return value

    @field_validator("parser")
    @classmethod
    def _validate_parser(cls, value: Any) -> Any:
        if value is not None and not isinstance(value, OutputParser):
            raise TypeError(
                f"parser must satisfy the OutputParser protocol, got {type(value).__name__}."
            )
        return value

    @field_validator("output_type")
    @classmethod
    def _validate_output_type(cls, value: Any) -> Any:
        if value is not None and not (isinstance(value, type) and issubclass(value, BaseModel)):
            raise TypeError(
                f"output_type must be a Pydantic BaseModel subclass, got {value!r}."
            )
        return value

    @field_validator("schema_name")
    @classmethod
    def _validate_schema_name(cls, value: str | None) -> str | None:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("schema_name must be a non-empty string or None.")
        return value.strip() if value is not None else None

    @model_validator(mode="after")
    def _validate_compatibility(self) -> OutputConfig:
        if self.parser is not None and self.output_type is not None:
            raise ValueError("Cannot specify both 'parser' and 'output_type' on OutputConfig.")
        if self.mode == "json_schema" and self.output_type is None:
            raise ValueError("mode='json_schema' requires 'output_type' to be set.")
        if self.mode == "text" and self.output_type is not None:
            raise ValueError("mode='text' is incompatible with 'output_type'.")
        if self.strict and (self.output_type is None or self.mode not in ("auto", "json_schema")):
            raise ValueError(
                "strict=True requires 'output_type' with mode='auto' or mode='json_schema'."
            )
        return self

    def resolve_mode(self) -> Literal["text", "json", "json_schema"]:
        """Resolve ``mode='auto'`` into a concrete output mode."""
        if self.mode != "auto":
            return self.mode
        if self.output_type is not None:
            return "json_schema"
        if isinstance(self.parser, (JsonParser, PydanticParser)):
            return "json"
        return "text"

    def resolve_parser(self) -> OutputParser[Any]:
        """Return the effective OutputParser for this configuration."""
        if self.parser is not None:
            return self.parser
        if self.output_type is not None:
            return PydanticParser(self.output_type)
        if self.resolve_mode() == "json":
            return JsonParser()
        return StrParser()

    def to_response_format(self) -> dict[str, Any] | None:
        """Build an OpenAI-compatible ``response_format`` payload, or ``None`` for text."""
        effective_mode = self.resolve_mode()
        if effective_mode == "text":
            return None
        if effective_mode == "json":
            return {"type": "json_object"}
        assert self.output_type is not None
        schema = self.output_type.model_json_schema()
        if self.strict:
            _enforce_strict_schema(schema)
        return {
            "type": "json_schema",
            "json_schema": {
                "name": self.schema_name or self.output_type.__name__,
                "schema": schema,
                "strict": self.strict,
            },
        }


def _enforce_strict_schema(node: Any) -> None:
    """Recursively set ``additionalProperties: False`` on object nodes for OpenAI strict mode."""
    if isinstance(node, dict):
        if node.get("type") == "object":
            node["additionalProperties"] = False
        for value in node.values():
            _enforce_strict_schema(value)
    elif isinstance(node, list):
        for item in node:
            _enforce_strict_schema(item)


def resolve_output_config(
    output_config: OutputConfig | None = None,
    output_type: type[BaseModel] | None = None,
    parser: OutputParser[Any] | None = None,
) -> OutputConfig | None:
    """Resolve Agent output configuration with precedence: output_config > parser > output_type."""
    if output_config is not None:
        if not isinstance(output_config, OutputConfig):
            raise TypeError(
                f"output_config must be an OutputConfig instance, got {type(output_config).__name__}."
            )
        return output_config
    if parser is not None:
        return OutputConfig(parser=parser)
    if output_type is not None:
        return OutputConfig(output_type=output_type)
    return None
