"""Tests for PDFLoader validation, safe opening, and encryption handling."""

from collections.abc import Iterator
from pathlib import Path

import pypdf
import pytest

from slimstack.loaders import PDFLoader, TextLoader
from slimstack.types.documents import Document


def _create_sample_pdf(path: Path, num_pages: int = 1, password: str | None = None) -> None:
    """Helper to generate a minimal valid PDF file."""
    writer = pypdf.PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=100, height=100)
    if password is not None:
        writer.encrypt(password)
    with path.open("wb") as f:
        writer.write(f)


def test_pdf_loader_independent_of_text_loader() -> None:
    assert not issubclass(PDFLoader, TextLoader)
    loader = PDFLoader()
    assert not isinstance(loader, TextLoader)


def test_pdf_loader_public_imports() -> None:
    from slimstack import PDFLoader as RootPDFLoader
    from slimstack.loaders import PDFLoader as PackagePDFLoader

    assert RootPDFLoader is PDFLoader
    assert PackagePDFLoader is PDFLoader


def test_pdf_loader_valid_opening_and_metadata(tmp_path: Path) -> None:
    pdf_path = tmp_path / "valid.pdf"
    _create_sample_pdf(pdf_path, num_pages=3)

    loader = PDFLoader()
    docs = loader.load(pdf_path)

    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert doc.metadata["source"] == str(pdf_path)
    assert doc.metadata["file_name"] == "valid.pdf"
    assert doc.metadata["size_bytes"] == pdf_path.stat().st_size
    assert doc.metadata["total_pages"] == 3


def test_pdf_loader_lazy_load_vs_load(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    _create_sample_pdf(pdf_path, num_pages=2)

    loader = PDFLoader()
    gen = loader.lazy_load(pdf_path)
    assert isinstance(gen, Iterator)

    doc = next(gen)
    assert doc.metadata["total_pages"] == 2
    with pytest.raises(StopIteration):
        next(gen)

    doc_list = loader.load(pdf_path)
    assert len(doc_list) == 1
    assert doc_list[0] == doc


def test_pdf_loader_missing_file_error(tmp_path: Path) -> None:
    loader = PDFLoader()
    missing_path = tmp_path / "nonexistent.pdf"

    with pytest.raises(FileNotFoundError, match="File not found"):
        loader.load(missing_path)


def test_pdf_loader_directory_error(tmp_path: Path) -> None:
    loader = PDFLoader()
    dir_path = tmp_path / "sub_directory"
    dir_path.mkdir()

    with pytest.raises(IsADirectoryError, match="Expected a regular file"):
        loader.load(dir_path)


def test_pdf_loader_max_bytes_protection(tmp_path: Path) -> None:
    pdf_path = tmp_path / "test_size.pdf"
    _create_sample_pdf(pdf_path, num_pages=1)
    file_size = pdf_path.stat().st_size

    # Allowed size
    docs = PDFLoader(max_bytes=file_size + 1000).load(pdf_path)
    assert len(docs) == 1

    # Exceeded size
    with pytest.raises(ValueError, match="exceeds max_bytes limit"):
        PDFLoader(max_bytes=10).load(pdf_path)

    # Negative max_bytes raises ValueError on initialization
    with pytest.raises(ValueError, match="max_bytes cannot be negative"):
        PDFLoader(max_bytes=-1)


def test_pdf_loader_corrupted_file_error(tmp_path: Path) -> None:
    corrupted_path = tmp_path / "corrupted.pdf"
    corrupted_path.write_bytes(b"This is completely invalid PDF header content")

    loader = PDFLoader()
    with pytest.raises(ValueError, match="Failed to read or parse PDF 'corrupted.pdf'"):
        loader.load(corrupted_path)


def test_pdf_loader_empty_file_error(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.pdf"
    empty_path.write_bytes(b"")

    loader = PDFLoader()
    with pytest.raises(ValueError, match="Failed to read or parse PDF 'empty.pdf'"):
        loader.load(empty_path)


def test_pdf_loader_encrypted_without_password_raises(tmp_path: Path) -> None:
    encrypted_path = tmp_path / "protected.pdf"
    _create_sample_pdf(encrypted_path, num_pages=1, password="supersecret")

    loader = PDFLoader()
    with pytest.raises(ValueError, match="is password-protected. Provide a password to decrypt"):
        loader.load(encrypted_path)


def test_pdf_loader_encrypted_with_wrong_password_raises(tmp_path: Path) -> None:
    encrypted_path = tmp_path / "protected.pdf"
    _create_sample_pdf(encrypted_path, num_pages=1, password="supersecret")

    loader = PDFLoader(password="wrongpassword")
    with pytest.raises(ValueError, match="Incorrect password for encrypted PDF 'protected.pdf'"):
        loader.load(encrypted_path)


def test_pdf_loader_encrypted_with_correct_password(tmp_path: Path) -> None:
    encrypted_path = tmp_path / "protected.pdf"
    _create_sample_pdf(encrypted_path, num_pages=2, password="supersecret")

    loader = PDFLoader(password="supersecret")
    docs = loader.load(encrypted_path)

    assert len(docs) == 1
    assert docs[0].metadata["total_pages"] == 2
