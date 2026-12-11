"""Base parser protocol and exception hierarchy for SlimStack."""

from __future__ import annotations

import re
from typing import Protocol, TypeVar, runtime_checkable

T_co = TypeVar("T_co", covariant=True)


class OutputParserError(Exception):
    """Base exception raised by SlimStack output parsers."""

    def __init__(
        self,
        message: str,
        *,
        raw_output: str | None = None,
        original_error: OutputParserError | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_output = raw_output
        self.original_error = original_error


class OutputParseError(OutputParserError):
    """Raised when raw model output cannot be parsed into the expected syntax."""


class OutputValidationError(OutputParserError):
    """Raised when parsed output fails schema or structural validation."""


@runtime_checkable
class OutputParser(Protocol[T_co]):
    """Protocol for parsing raw text model outputs into typed Python values."""

    def parse(self, text: str) -> T_co:
        """Parse raw text output into a structured value."""
        ...

    def get_format_instructions(self) -> str:
        """Return model-facing formatting instructions for this parser."""
        ...


def _unwrap_fence(text: str, lang: str) -> str | None:
    """Extract the inner content of the first Markdown fenced code block, if present."""
    pattern = re.compile(
        rf"```(?:{re.escape(lang)}|{re.escape(lang.upper())})?(?:\s*\n|\s+)(.*?)\s*```",
        re.DOTALL,
    )
    match = pattern.search(text)
    if match is None:
        return None
    return match.group(1).strip()
