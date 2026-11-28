"""Minimal text document loader for SlimStack."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from slimstack.types.documents import Document


class TextLoader:
    """Loads plain text files into SlimStack Document objects."""

    def __init__(self, encoding: str = "utf-8", errors: str = "strict") -> None:
        self.encoding = encoding
        self.errors = errors

    def lazy_load(self, source: str | Path) -> Iterator[Document]:
        """Lazily load text from a file path and yield Document instances."""
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.is_dir():
            raise IsADirectoryError(f"Expected a regular file, but found a directory: {path}")
        if not path.is_file():
            raise ValueError(f"Source is not a regular file: {path}")

        try:
            text = path.read_text(encoding=self.encoding, errors=self.errors)
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Failed to decode '{path.name}' using encoding '{self.encoding}': {exc}"
            ) from exc

        yield Document(content=text, metadata={"source": str(path)})

    def load(self, source: str | Path) -> list[Document]:
        """Load text from a file path and return a list containing all Document instances."""
        return list(self.lazy_load(source))
