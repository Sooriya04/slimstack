"""Markdown output parser with optional required-section validation."""

from __future__ import annotations

import re
from collections.abc import Sequence

from slimstack.parsers.base import OutputParseError, OutputValidationError

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)


class MarkdownParser:
    """Return Markdown text and optionally validate required section headings."""

    def __init__(
        self,
        required_sections: Sequence[str] | None = None,
        *,
        strip: bool = True,
        case_sensitive: bool = False,
    ) -> None:
        sections: list[str] = []
        if required_sections is not None:
            if isinstance(required_sections, (str, bytes)):
                raise TypeError("required_sections must be a sequence of section names, not str.")
            for sec in required_sections:
                if not isinstance(sec, str) or not sec.strip():
                    raise ValueError("Each required section must be a non-empty string.")
                sections.append(sec.strip())
        self.required_sections: tuple[str, ...] = tuple(sections)
        self.strip = strip
        self.case_sensitive = case_sensitive

    def parse(self, text: str) -> str:
        """Validate Markdown text and return it."""
        if not isinstance(text, str):
            raise OutputParseError(
                f"Expected str output, got {type(text).__name__}."
            )
        output = text.strip() if self.strip else text

        if self.required_sections:
            headings = [m.group(1).strip() for m in _HEADING_RE.finditer(output)]
            if not self.case_sensitive:
                present = {h.casefold() for h in headings}
                missing = [s for s in self.required_sections if s.casefold() not in present]
            else:
                present = set(headings)
                missing = [s for s in self.required_sections if s not in present]
            if missing:
                raise OutputValidationError(
                    f"Missing required Markdown section(s): {', '.join(missing)}.",
                    raw_output=text,
                )
        return output

    def get_format_instructions(self) -> str:
        """Return Markdown formatting instructions."""
        if not self.required_sections:
            return "Return your response formatted as Markdown."
        joined = ", ".join(f"## {s}" for s in self.required_sections)
        return f"Return your response as Markdown containing these sections: {joined}."
