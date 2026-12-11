"""List output parser for SlimStack."""

from __future__ import annotations

import re

from slimstack.parsers.base import OutputParseError

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


class ListParser:
    """Parse newline/bulleted or delimiter-separated items into ``list[str]``."""

    def __init__(
        self,
        *,
        separator: str | None = None,
        strip_items: bool = True,
        allow_empty: bool = False,
    ) -> None:
        if separator is not None and (not isinstance(separator, str) or separator == ""):
            raise ValueError("separator must be a non-empty string or None.")
        self.separator = separator
        self.strip_items = strip_items
        self.allow_empty = allow_empty

    def parse(self, text: str) -> list[str]:
        """Parse ``text`` into a ``list[str]``."""
        if not isinstance(text, str):
            raise OutputParseError(f"Expected str output, got {type(text).__name__}.")

        if self.separator is not None:
            raw_items = text.split(self.separator)
        else:
            raw_items = [_BULLET_PREFIX_RE.sub("", line) for line in text.splitlines()]

        items = [item.strip() if self.strip_items else item for item in raw_items]
        items = [item for item in items if item != ""]

        if not items and not self.allow_empty:
            raise OutputParseError("Parsed list is empty.", raw_output=text)
        return items

    def get_format_instructions(self) -> str:
        """Return list formatting instructions."""
        if self.separator is not None:
            return f"Return a list of items separated by {self.separator!r}."
        return "Return a newline-separated list of items (one item per line)."
