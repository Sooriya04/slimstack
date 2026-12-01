"""Minimal text document loader for SlimStack."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from slimstack.loaders._utils import validate_file, validate_max_bytes
from slimstack.types.documents import Document


class TextLoader:
    """Loads plain text files into SlimStack Document objects."""

    _newline: str | None = None

    def __init__(
        self,
        encoding: str = "utf-8-sig",
        errors: str = "strict",
        max_bytes: int | None = None,
    ) -> None:
        validate_max_bytes(max_bytes)
        self.encoding = encoding
        self.errors = errors
        self.max_bytes = max_bytes

    def _read_file(self, path: Path) -> str:
        """Read and decode file contents, wrapping UnicodeDecodeError with context."""
        try:
            with path.open("r", encoding=self.encoding, errors=self.errors, newline=self._newline) as f:
                return f.read()
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Failed to decode '{path.name}' using encoding '{self.encoding}': {exc}"
            ) from exc

    def lazy_load(self, source: str | Path) -> Iterator[Document]:
        """Lazily load text from a file path and yield Document instances."""
        path, size_bytes = validate_file(source, self.max_bytes)

        text = self._read_file(path)

        yield Document(
            content=text,
            metadata={
                "source": str(path),
                "file_name": path.name,
                "size_bytes": size_bytes,
            },
        )

    def load(self, source: str | Path) -> list[Document]:
        """Load text from a file path and return a list containing all Document instances."""
        return list(self.lazy_load(source))
