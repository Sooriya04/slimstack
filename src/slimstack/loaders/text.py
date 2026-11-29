"""Minimal text document loader for SlimStack."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from slimstack.types.documents import Document


class TextLoader:
    """Loads plain text files into SlimStack Document objects."""

    def __init__(
        self,
        encoding: str = "utf-8-sig",
        errors: str = "strict",
        max_bytes: int | None = None,
    ) -> None:
        if max_bytes is not None and max_bytes < 0:
            raise ValueError(f"max_bytes cannot be negative, got {max_bytes}")
        self.encoding = encoding
        self.errors = errors
        self.max_bytes = max_bytes

    def _read_file(self, path: Path) -> str:
        """Read and decode file contents, wrapping UnicodeDecodeError with context."""
        try:
            return path.read_text(encoding=self.encoding, errors=self.errors)
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Failed to decode '{path.name}' using encoding '{self.encoding}': {exc}"
            ) from exc

    def lazy_load(self, source: str | Path) -> Iterator[Document]:
        """Lazily load text from a file path and yield Document instances."""
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.is_dir():
            raise IsADirectoryError(f"Expected a regular file, but found a directory: {path}")
        if not path.is_file():
            raise ValueError(f"Source is not a regular file: {path}")

        size_bytes = path.stat().st_size
        if self.max_bytes is not None and size_bytes > self.max_bytes:
            raise ValueError(
                f"File '{path}' exceeds max_bytes limit of {self.max_bytes} bytes (file size: {size_bytes} bytes)"
            )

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
