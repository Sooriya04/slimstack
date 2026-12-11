"""Pydantic v2 schema output parser for SlimStack."""

from __future__ import annotations

import json
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from slimstack.parsers.base import OutputValidationError
from slimstack.parsers.json import JsonParser

ModelT = TypeVar("ModelT", bound=BaseModel)


class PydanticParser(Generic[ModelT]):
    """Parse JSON model output and validate it against a Pydantic v2 BaseModel."""

    def __init__(self, model: type[ModelT]) -> None:
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            raise TypeError(
                f"model must be a Pydantic BaseModel subclass, got {model!r}."
            )
        self.model = model
        self._json_parser = JsonParser()

    def parse(self, text: str) -> ModelT:
        """Parse ``text`` as JSON and validate against ``self.model``."""
        data = self._json_parser.parse(text)
        try:
            return self.model.model_validate(data)
        except ValidationError as exc:
            raise OutputValidationError(
                f"Output failed validation for {self.model.__name__}: {exc}",
                raw_output=text,
            ) from exc

    def get_format_instructions(self) -> str:
        """Return JSON schema formatting instructions for ``self.model``."""
        schema = json.dumps(self.model.model_json_schema(), ensure_ascii=False)
        return (
            "Return only valid JSON matching this JSON Schema "
            f"(no commentary or markdown fences):\n{schema}"
        )
