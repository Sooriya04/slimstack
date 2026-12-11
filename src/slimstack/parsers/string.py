"""Plain-string output parser for SlimStack."""

from __future__ import annotations

from slimstack.parsers.base import OutputParseError


class StrParser:
    """Pass-through parser returning raw text (optionally stripped)."""

    def __init__(self, *, strip: bool = False) -> None:
        self.strip = strip

    def parse(self, text: str) -> str:
        """Validate and return the string output."""
        if not isinstance(text, str):
            raise OutputParseError(
                f"Expected str output, got {type(text).__name__}."
            )
        return text.strip() if self.strip else text

    def get_format_instructions(self) -> str:
        """Plain string output requires no special formatting instructions."""
        return ""
