"""Minimal text document loader for SlimStack."""

from __future__ import annotations

from pathlib import Path

from slimstack.types.documents import Document


class TextLoader:
    """Loads plain text files into SlimStack Document objects."""

    def __init__(self, encoding: str = "utf-8", errors: str = "strict") -> None:
        self.encoding = encoding
        self.errors = errors

    def load(self, source: str | Path) -> list[Document]:
        """Load text from a file path and return a list containing a single Document."""
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.is_dir():
            raise IsADirectoryError(f"Expected a file, but found a directory: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Source is not a regular file: {path}")

        text = path.read_text(encoding=self.encoding, errors=self.errors)
        return [Document(content=text, metadata={"source": str(path)})]
