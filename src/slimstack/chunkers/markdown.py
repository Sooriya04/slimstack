"""Markdown-aware document chunker for SlimStack."""

from __future__ import annotations

import re
from collections.abc import Iterable
from uuid import uuid4

from slimstack.chunkers.recursive import RESERVED_METADATA_KEYS, RecursiveTextChunker
from slimstack.types.documents import Chunk, Document

_HEADING_RE = re.compile(r"^[ ]{0,3}(#{1,3})[ \t]+(.+?)[ \t]*#*$")
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")


class MarkdownChunker:
    """Split Markdown documents by heading hierarchy while protecting fenced code blocks."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> None:
        self._splitter = RecursiveTextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, documents: Document | Iterable[Document]) -> list[Chunk]:
        """Chunk one or more Markdown Documents into Chunk objects with heading breadcrumbs."""
        docs = [documents] if isinstance(documents, Document) else documents
        chunks: list[Chunk] = []

        for doc in docs:
            conflicting = RESERVED_METADATA_KEYS.intersection(doc.metadata)
            if conflicting:
                raise ValueError(
                    f"Document metadata contains reserved chunker keys: {sorted(conflicting)}"
                )

            if not doc.content or not doc.content.strip():
                continue

            sections = self._parse_sections(doc.content)
            chunk_idx = 0

            for sec_start, sec_end, headers in sections:
                section_text = doc.content[sec_start:sec_end]
                for rel_start, rel_end in self._splitter._split_spans(section_text):
                    start_char = sec_start + rel_start
                    end_char = sec_start + rel_end
                    meta = dict(doc.metadata)
                    for key in ("h1", "h2", "h3"):
                        meta.pop(key, None)
                    meta.update(headers)
                    meta.update(
                        {
                            "chunk_index": chunk_idx,
                            "start_char": start_char,
                            "end_char": end_char,
                        }
                    )
                    chunks.append(
                        Chunk(
                            id=str(uuid4()),
                            doc_id=doc.id,
                            content=doc.content[start_char:end_char],
                            metadata=meta,
                        )
                    )
                    chunk_idx += 1

        return chunks

    def _parse_sections(self, text: str) -> list[tuple[int, int, dict[str, str]]]:
        sections: list[tuple[int, int, dict[str, str]]] = []
        current_headers: dict[str, str] = {}
        section_start = 0
        offset = 0

        fence_char: str | None = None
        fence_len = 0

        for line in text.splitlines(keepends=True):
            line_no_nl = line.rstrip("\r\n")

            if fence_char is not None:
                stripped_left = line_no_nl.lstrip(" ")
                if len(line_no_nl) - len(stripped_left) <= 3:
                    marker_only = stripped_left.rstrip(" ")
                    if len(marker_only) >= fence_len and set(marker_only) == {fence_char}:
                        fence_char = None
                        fence_len = 0
                offset += len(line)
                continue

            fence_match = _FENCE_OPEN_RE.match(line_no_nl)
            if fence_match:
                marker = fence_match.group(1)
                info = fence_match.group(2)
                # CommonMark: backtick fence info strings cannot contain backticks
                if not (marker[0] == "`" and "`" in info):
                    fence_char = marker[0]
                    fence_len = len(marker)
                    offset += len(line)
                    continue

            heading_match = _HEADING_RE.match(line_no_nl)
            if heading_match:
                if offset > section_start and text[section_start:offset].strip():
                    sections.append((section_start, offset, dict(current_headers)))

                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                if level == 1:
                    current_headers = {"h1": title}
                elif level == 2:
                    current_headers = {
                        k: v for k, v in current_headers.items() if k == "h1"
                    }
                    current_headers["h2"] = title
                else:
                    current_headers = {
                        k: v for k, v in current_headers.items() if k in ("h1", "h2")
                    }
                    current_headers["h3"] = title

                section_start = offset

            offset += len(line)

        if offset > section_start and text[section_start:offset].strip():
            sections.append((section_start, offset, dict(current_headers)))

        return sections
