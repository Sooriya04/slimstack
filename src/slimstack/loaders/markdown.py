"""Markdown document loader with frontmatter and header-aware sectioning."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from slimstack.loaders.text import TextLoader
from slimstack.types.documents import Document


def _extract_frontmatter(text: str) -> tuple[str, dict[str, Any]]:
    """Extract YAML frontmatter at line 0 if present."""
    if not text.startswith("---"):
        return text, {}

    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", text, re.DOTALL)
    if not match:
        return text, {}

    raw_frontmatter, body = match.group(1), match.group(2)
    metadata: dict[str, Any] = {}
    for line in raw_frontmatter.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and (
                (val.startswith('"') and val.endswith('"'))
                or (val.startswith("'") and val.endswith("'"))
            ):
                val = val[1:-1]
            if val.lower() == "true":
                metadata[key] = True
            elif val.lower() == "false":
                metadata[key] = False
            elif val.isdigit():
                metadata[key] = int(val)
            else:
                metadata[key] = val

    return body, metadata


def _split_markdown_sections(text: str) -> list[tuple[str | None, int | None, str]]:
    """Split markdown text into (header_title, header_level, content) tuples.

    Tracks code blocks (``` or ~~~) so '#' characters inside code blocks
    are treated as code comments and not header split points.
    """
    lines = text.splitlines(keepends=True)
    sections: list[tuple[str | None, int | None, list[str]]] = []

    current_header: str | None = None
    current_level: int | None = None
    current_lines: list[str] = []

    in_code_fence = False
    fence_char = ""

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            char = stripped[:3]
            if not in_code_fence:
                in_code_fence = True
                fence_char = char
            elif stripped.startswith(fence_char):
                in_code_fence = False
                fence_char = ""

        if not in_code_fence:
            m = re.match(r"^(#{1,6})\s+(.+?)\s*#*$", stripped)
            if m:
                if current_lines or current_header is not None:
                    sections.append((current_header, current_level, "".join(current_lines).strip()))
                    current_lines = []
                current_level = len(m.group(1))
                current_header = m.group(2).strip()
                continue

        current_lines.append(line)

    if current_lines or current_header is not None:
        sections.append((current_header, current_level, "".join(current_lines).strip()))

    return [(h, lvl, c) for h, lvl, c in sections if c or h is not None]


class MarkdownLoader(TextLoader):
    """Loads Markdown files into SlimStack Document objects with optional sectioning."""

    def __init__(
        self,
        encoding: str = "utf-8-sig",
        errors: str = "strict",
        max_bytes: int | None = None,
        *,
        split_by_headers: bool = False,
        extract_frontmatter: bool = True,
    ) -> None:
        super().__init__(encoding=encoding, errors=errors, max_bytes=max_bytes)
        self.split_by_headers = split_by_headers
        self.extract_frontmatter = extract_frontmatter

    def lazy_load(self, source: str | Path) -> Iterator[Document]:
        """Lazily load markdown text, parsing frontmatter and optional header sections."""
        base_doc = next(super().lazy_load(source))
        text = base_doc.content
        metadata = dict(base_doc.metadata)

        if self.extract_frontmatter:
            text, fm_meta = _extract_frontmatter(text)
            metadata.update(fm_meta)

        if not self.split_by_headers:
            yield Document(content=text, metadata=metadata)
            return

        sections = _split_markdown_sections(text)
        if not sections:
            yield Document(content="", metadata=metadata)
            return

        for header, level, content in sections:
            sec_meta = dict(metadata)
            if header is not None:
                sec_meta["header"] = header
                sec_meta["header_level"] = level
            yield Document(content=content, metadata=sec_meta)
