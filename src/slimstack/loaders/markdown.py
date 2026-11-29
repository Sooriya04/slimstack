"""Minimal markdown document loader for SlimStack preserving raw content."""

from __future__ import annotations

from pathlib import Path

from slimstack.loaders.text import TextLoader


class MarkdownLoader(TextLoader):
    """Loads Markdown (.md) files verbatim into SlimStack Document objects.

    Preserves exact markdown content, frontmatter, code blocks, tables,
    and line ending conventions (CRLF, LF, CR) using newline="" file reading.
    """

    def _read_file(self, path: Path) -> str:
        try:
            with path.open("r", encoding=self.encoding, errors=self.errors, newline="") as f:
                return f.read()
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Failed to decode '{path.name}' using encoding '{self.encoding}': {exc}"
            ) from exc
