"""XML output parser for SlimStack."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from slimstack.parsers.base import OutputParseError, OutputValidationError

_XML_FENCE_RE = re.compile(r"```(?:xml|XML)?\s*\n(.*?)\n?\s*```", re.DOTALL)


class XmlParser:
    """Parse XML text into an ``xml.etree.ElementTree.Element``."""

    def __init__(self, *, root_tag: str | None = None) -> None:
        if root_tag is not None and (not isinstance(root_tag, str) or not root_tag.strip()):
            raise ValueError("root_tag must be a non-empty string or None.")
        self.root_tag = root_tag.strip() if root_tag is not None else None

    def parse(self, text: str) -> ET.Element:
        """Parse ``text`` as XML, unwrapping Markdown fences if needed."""
        if not isinstance(text, str):
            raise OutputParseError(f"Expected str output, got {type(text).__name__}.")
        stripped = text.strip()
        if not stripped:
            raise OutputParseError("Cannot parse empty output as XML.", raw_output=text)

        try:
            element = ET.fromstring(stripped)
        except ET.ParseError as first_exc:
            match = _XML_FENCE_RE.search(stripped)
            if match is not None:
                try:
                    element = ET.fromstring(match.group(1).strip())
                except ET.ParseError as fenced_exc:
                    raise OutputParseError(
                        f"Failed to parse XML output: {fenced_exc}",
                        raw_output=text,
                    ) from fenced_exc
            else:
                raise OutputParseError(
                    f"Failed to parse XML output: {first_exc}",
                    raw_output=text,
                ) from first_exc

        if self.root_tag is not None and element.tag != self.root_tag:
            raise OutputValidationError(
                f"Expected XML root tag {self.root_tag!r}, got {element.tag!r}.",
                raw_output=text,
            )
        return element

    def get_format_instructions(self) -> str:
        """Return XML formatting instructions."""
        if self.root_tag is not None:
            return f"Return only valid XML with root element <{self.root_tag}>."
        return "Return only valid XML with no surrounding commentary."
