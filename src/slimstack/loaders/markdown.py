"""Minimal markdown document loader for SlimStack preserving raw content."""

from __future__ import annotations

from slimstack.loaders.text import TextLoader


class MarkdownLoader(TextLoader):
    """Loads Markdown (.md) files verbatim into SlimStack Document objects.

    Preserves exact markdown content, frontmatter, code blocks, tables,
    and line ending conventions (CRLF, LF, CR) using newline="" file reading.
    """

    _newline: str | None = ""
