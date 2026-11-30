"""PDF document loader for SlimStack using pypdf."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pypdf
from pypdf.errors import PdfReadError, PyPdfError

from slimstack.types.documents import Document


class PDFLoader:
    """Loads PDF documents into SlimStack Document objects using pypdf."""

    def __init__(
        self,
        password: str | None = None,
        max_bytes: int | None = None,
    ) -> None:
        if max_bytes is not None and max_bytes < 0:
            raise ValueError(f"max_bytes cannot be negative, got {max_bytes}")
        self.password = password
        self.max_bytes = max_bytes

    def _validate_path(self, source: str | Path) -> tuple[Path, int]:
        """Validate path existence, regular-file status, and size limits."""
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
                f"File '{path}' exceeds max_bytes limit of {self.max_bytes} bytes "
                f"(file size: {size_bytes} bytes)"
            )
        return path, size_bytes

    def _open_pdf(self, path: Path) -> pypdf.PdfReader:
        """Safely open, validate, and decrypt a PDF file."""
        try:
            reader = pypdf.PdfReader(path)
        except (PdfReadError, PyPdfError, ValueError) as exc:
            raise ValueError(f"Failed to read or parse PDF '{path.name}': {exc}") from exc

        if reader.is_encrypted:
            if self.password is None:
                reader.close()
                raise ValueError(
                    f"File '{path.name}' is password-protected. Provide a password to decrypt."
                )
            try:
                result = reader.decrypt(self.password)
            except Exception as exc:
                reader.close()
                raise ValueError(f"Failed to decrypt PDF '{path.name}': {exc}") from exc

            if result == pypdf.PasswordType.NOT_DECRYPTED:
                reader.close()
                raise ValueError(f"Incorrect password for encrypted PDF '{path.name}'.")

        return reader

    def _extract_page_text(self, page: pypdf.PageObject) -> str:
        """Extract text from an individual PDF page, returning empty string if unextractable."""
        try:
            return page.extract_text() or ""
        except Exception:
            return ""

    def lazy_load(self, source: str | Path) -> Iterator[Document]:
        """Lazily validate, open, and yield one Document per PDF page."""
        path, size_bytes = self._validate_path(source)
        reader = self._open_pdf(path)
        try:
            try:
                pages = reader.pages
                total_pages = len(pages)
            except Exception as exc:
                raise ValueError(f"Failed to parse pages in PDF '{path.name}': {exc}") from exc

            for idx, page in enumerate(pages):
                text = self._extract_page_text(page)
                yield Document(
                    content=text,
                    metadata={
                        "source": str(path),
                        "file_name": path.name,
                        "page": idx,
                        "page_number": idx + 1,
                        "size_bytes": size_bytes,
                        "total_pages": total_pages,
                    },
                )
        finally:
            reader.close()

    def load(self, source: str | Path) -> list[Document]:
        """Load documents into memory as a list."""
        return list(self.lazy_load(source))
