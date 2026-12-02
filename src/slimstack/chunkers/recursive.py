"""Recursive text chunker for SlimStack."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from uuid import uuid4

from slimstack.types.documents import Chunk, Document

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")
RESERVED_METADATA_KEYS: frozenset[str] = frozenset({"chunk_index", "start_char", "end_char"})


class RecursiveTextChunker:
    """Split documents into overlapping chunks using prioritized separators."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators)

    def split_text(self, text: str) -> list[str]:
        """Split raw text into chunks respecting chunk_size and separator priority."""
        return [text[start:end] for start, end in self._split_spans(text)]

    def chunk(self, documents: Document | Iterable[Document]) -> list[Chunk]:
        """Chunk one or more Documents independently into Chunk objects with offsets."""
        docs = [documents] if isinstance(documents, Document) else documents
        chunks: list[Chunk] = []
        for doc in docs:
            conflicting = RESERVED_METADATA_KEYS.intersection(doc.metadata)
            if conflicting:
                raise ValueError(
                    f"Document metadata contains reserved chunker keys: {sorted(conflicting)}"
                )
            spans = self._split_spans(doc.content)
            for idx, (start_char, end_char) in enumerate(spans):
                meta = dict(doc.metadata)
                meta.update(
                    {
                        "chunk_index": idx,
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
        return chunks

    def _split_spans(self, text: str) -> list[tuple[int, int]]:
        if not text or not text.strip():
            return []
        return self._split_recursive_spans(text, 0, len(text), self.separators)

    def _split_recursive_spans(
        self,
        text: str,
        start: int,
        end: int,
        separators: tuple[str, ...],
    ) -> list[tuple[int, int]]:
        if end - start <= self.chunk_size:
            return [(start, end)] if text[start:end].strip() else []

        if not separators:
            return self._split_hard_spans(start, end)

        sep = separators[0]
        remaining = separators[1:]
        sub_spans = self._find_sub_spans(text, start, end, sep)

        if len(sub_spans) <= 1 and sep not in text[start:end]:
            return self._split_recursive_spans(text, start, end, remaining)

        spans: list[tuple[int, int]] = []
        current_group: list[tuple[int, int]] = []

        for sub_start, sub_end in sub_spans:
            if sub_end - sub_start > self.chunk_size:
                if current_group:
                    spans.append((current_group[0][0], current_group[-1][1]))
                    current_group = []
                spans.extend(self._split_recursive_spans(text, sub_start, sub_end, remaining))
                continue

            if not current_group:
                current_group.append((sub_start, sub_end))
            elif sub_end - current_group[0][0] <= self.chunk_size:
                current_group.append((sub_start, sub_end))
            else:
                spans.append((current_group[0][0], current_group[-1][1]))
                current_group = self._carry_overlap_spans(
                    current_group, sub_start, sub_end
                )

        if current_group:
            spans.append((current_group[0][0], current_group[-1][1]))

        return [(s, e) for s, e in spans if text[s:e].strip()]

    def _find_sub_spans(
        self, text: str, start: int, end: int, sep: str
    ) -> list[tuple[int, int]]:
        sub_spans: list[tuple[int, int]] = []
        cursor = start
        sep_len = len(sep)
        while cursor < end:
            idx = text.find(sep, cursor, end)
            if idx == -1:
                if cursor < end:
                    sub_spans.append((cursor, end))
                break
            if idx > cursor:
                sub_spans.append((cursor, idx))
            cursor = idx + sep_len
        return sub_spans

    def _carry_overlap_spans(
        self,
        previous: list[tuple[int, int]],
        next_start: int,
        next_end: int,
    ) -> list[tuple[int, int]]:
        if self.chunk_overlap <= 0:
            return [(next_start, next_end)]

        prev_end = previous[-1][1]
        overlap_parts: list[tuple[int, int]] = []
        for s, e in reversed(previous):
            if prev_end - s > self.chunk_overlap:
                break
            if next_end - s > self.chunk_size:
                break
            overlap_parts.insert(0, (s, e))

        return [*overlap_parts, (next_start, next_end)]

    def _split_hard_spans(self, start: int, end: int) -> list[tuple[int, int]]:
        step = self.chunk_size - self.chunk_overlap
        return [(i, min(i + self.chunk_size, end)) for i in range(start, end, step)]
