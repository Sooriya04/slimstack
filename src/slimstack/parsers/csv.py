"""CSV output parser for SlimStack."""

from __future__ import annotations

import csv
import io
import re

from slimstack.parsers.base import OutputParseError, OutputValidationError

_CSV_FENCE_RE = re.compile(r"```(?:csv|CSV)?\s*\n(.*?)\n?\s*```", re.DOTALL)


class CsvParser:
    """Parse CSV text into structured rows (dicts with headers or string lists)."""

    def __init__(self, *, has_header: bool = True, delimiter: str = ",") -> None:
        if not isinstance(delimiter, str) or len(delimiter) != 1:
            raise ValueError("delimiter must be a single character string.")
        self.has_header = has_header
        self.delimiter = delimiter

    def parse(self, text: str) -> list[dict[str, str]] | list[list[str]]:
        """Parse ``text`` as CSV rows."""
        if not isinstance(text, str):
            raise OutputParseError(f"Expected str output, got {type(text).__name__}.")
        stripped = text.strip()
        if not stripped:
            raise OutputParseError("Cannot parse empty output as CSV.", raw_output=text)

        match = _CSV_FENCE_RE.search(stripped)
        content = match.group(1).strip() if match is not None else stripped
        if not content:
            raise OutputParseError("Cannot parse empty output as CSV.", raw_output=text)

        reader = csv.reader(io.StringIO(content), delimiter=self.delimiter)
        rows = [row for row in reader if row and any(cell != "" for cell in row)]
        if not rows:
            raise OutputParseError("No CSV rows found in output.", raw_output=text)

        if not self.has_header:
            return rows

        headers = rows[0]
        if any(not h.strip() for h in headers):
            raise OutputValidationError(
                "CSV header row contains empty column names.",
                raw_output=text,
            )

        parsed: list[dict[str, str]] = []
        for idx, row in enumerate(rows[1:], start=2):
            if len(row) != len(headers):
                raise OutputValidationError(
                    f"CSV row {idx} has {len(row)} column(s), expected {len(headers)}.",
                    raw_output=text,
                )
            parsed.append(dict(zip(headers, row)))
        return parsed

    def get_format_instructions(self) -> str:
        """Return CSV formatting instructions."""
        header_note = "with a header row" if self.has_header else "without a header row"
        return f"Return only valid CSV {header_note} using '{self.delimiter}' as the delimiter."
