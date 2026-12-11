"""PDF document loader for SlimStack using pypdf."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from slimstack.loaders._utils import validate_file, validate_max_bytes
from slimstack.types.documents import Document

if TYPE_CHECKING:
    import pypdf


def _import_pypdf() -> Any:
    try:
        import pypdf

        return pypdf
    except ImportError as exc:
        raise ImportError(
            "pypdf is required for PDFLoader. Install with: pip install slimstack[pdf]"
        ) from exc


class PDFLoader:
    """Loads PDF documents into SlimStack Document objects using pypdf."""

    def __init__(
        self,
        password: str | None = None,
        max_bytes: int | None = None,
    ) -> None:
        _import_pypdf()
        validate_max_bytes(max_bytes)
        self.password = password
        self.max_bytes = max_bytes

    def _open_pdf(self, path: Path) -> pypdf.PdfReader:
        """Safely open, validate, and decrypt a PDF file."""
        pypdf = _import_pypdf()
        from pypdf.errors import PdfReadError, PyPdfError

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
        path, size_bytes = validate_file(source, self.max_bytes)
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
