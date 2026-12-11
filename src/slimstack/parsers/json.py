"""JSON output parser with Markdown-fence handling for SlimStack."""

from __future__ import annotations

import json
import re
from typing import Any

from slimstack.parsers.base import OutputParseError

_FENCED_BLOCK_RE = re.compile(
    r"```(?:json|JSON)?\s*\n(.*?)\n?\s*```",
    re.DOTALL,
)


def _reject_nonstandard_json_constant(token: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {token!r}")


def _extract_fenced_content(text: str) -> str | None:
    """Return the content of the first Markdown fenced block, if present."""
    match = _FENCED_BLOCK_RE.search(text)
    if match is None:
        return None
    return match.group(1).strip()


class JsonParser:
    """Parse raw or Markdown-fenced JSON (objects, arrays, or primitives)."""

    def parse(self, text: str) -> Any:
        """Parse ``text`` as valid JSON, unwrapping Markdown code fences if needed."""
        if not isinstance(text, str):
            raise OutputParseError(
                f"Expected str output, got {type(text).__name__}."
            )

        stripped = text.strip()
        if not stripped:
            raise OutputParseError(
                "Cannot parse empty output as JSON.",
                raw_output=text,
            )

        try:
            return json.loads(stripped, parse_constant=_reject_nonstandard_json_constant)
        except (json.JSONDecodeError, ValueError) as first_exc:
            fenced = _extract_fenced_content(stripped)
            if fenced:
                try:
                    return json.loads(
                        fenced,
                        parse_constant=_reject_nonstandard_json_constant,
                    )
                except (json.JSONDecodeError, ValueError) as fenced_exc:
                    raise OutputParseError(
                        f"Failed to parse JSON output: {fenced_exc}",
                        raw_output=text,
                    ) from fenced_exc

            raise OutputParseError(
                f"Failed to parse JSON output: {first_exc}",
                raw_output=text,
            ) from first_exc

    def get_format_instructions(self) -> str:
        """Return instructions telling the model to emit valid JSON."""
        return "Return only valid JSON with no surrounding commentary or markdown fences."
