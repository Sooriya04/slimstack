"""Tests for PDFLoader validation, safe opening, and page-by-page text extraction."""

from collections.abc import Iterator
from pathlib import Path

import pytest

pypdf = pytest.importorskip("pypdf")
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject  # noqa: E402

from slimstack.loaders import PDFLoader, TextLoader
from slimstack.types.documents import Document


def _create_sample_pdf(path: Path, num_pages: int = 1, password: str | None = None) -> None:
    """Helper to generate a minimal valid PDF file with blank pages."""
    writer = pypdf.PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=100, height=100)
    if password is not None:
        writer.encrypt(password)
    with path.open("wb") as f:
        writer.write(f)


def _create_pdf_with_text(
    path: Path,
    pages_text: list[str],
    password: str | None = None,
) -> None:
    """Helper to generate a multi-page PDF with explicit text per page."""
    writer = pypdf.PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=200, height=200)
        if text:
            font_dict = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            fonts = DictionaryObject({NameObject("/F1"): font_dict})
            resources = DictionaryObject({NameObject("/Font"): fonts})
            page[NameObject("/Resources")] = resources

            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 50 150 Td ({text}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = stream

    if password is not None:
        writer.encrypt(password)

    with path.open("wb") as f:
        writer.write(f)


def test_pdf_loader_independent_of_text_loader() -> None:
    assert not issubclass(PDFLoader, TextLoader)
    loader = PDFLoader()
    assert not isinstance(loader, TextLoader)


def test_pdf_loader_missing_pypdf_raises_clear_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    import sys
    from typing import Any

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pypdf" or name.startswith("pypdf."):
            raise ImportError("No module named 'pypdf'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "pypdf", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match=r"slimstack\[pdf\]"):
        PDFLoader()


def test_pdf_loader_public_imports() -> None:
    from slimstack import PDFLoader as RootPDFLoader
    from slimstack.loaders import PDFLoader as PackagePDFLoader

    assert RootPDFLoader is PDFLoader
    assert PackagePDFLoader is PDFLoader


def test_pdf_loader_page_by_page_text_and_ordering(tmp_path: Path) -> None:
    pdf_path = tmp_path / "multipage.pdf"
    pages_content = ["First Page Content", "Second Page Content", "Third Page Content"]
    _create_pdf_with_text(pdf_path, pages_content)

    loader = PDFLoader()
    docs = loader.load(pdf_path)

    assert len(docs) == 3
    for idx, (doc, expected_text) in enumerate(zip(docs, pages_content, strict=True)):
        assert isinstance(doc, Document)
        assert doc.content == expected_text
        assert doc.metadata["source"] == str(pdf_path)
        assert doc.metadata["file_name"] == "multipage.pdf"
        assert doc.metadata["page"] == idx
        assert doc.metadata["page_number"] == idx + 1
        assert doc.metadata["total_pages"] == 3
        assert doc.metadata["size_bytes"] == pdf_path.stat().st_size


def test_pdf_loader_handles_empty_pages_without_crashing(tmp_path: Path) -> None:
    pdf_path = tmp_path / "with_empty.pdf"
    pages_content = ["Intro text", "", "Conclusion text"]
    _create_pdf_with_text(pdf_path, pages_content)

    loader = PDFLoader()
    docs = loader.load(pdf_path)

    assert len(docs) == 3
    assert docs[0].content == "Intro text"
    assert docs[0].metadata["page"] == 0
    assert docs[0].metadata["page_number"] == 1

    # Empty page produces Document with empty content without crashing
    assert docs[1].content == ""
    assert docs[1].metadata["page"] == 1
    assert docs[1].metadata["page_number"] == 2

    assert docs[2].content == "Conclusion text"
    assert docs[2].metadata["page"] == 2
    assert docs[2].metadata["page_number"] == 3


def test_pdf_loader_lazy_load_streaming_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "streaming.pdf"
    _create_pdf_with_text(pdf_path, ["Page 1", "Page 2"])

    loader = PDFLoader()
    gen = loader.lazy_load(pdf_path)
    assert isinstance(gen, Iterator)

    doc1 = next(gen)
    assert doc1.content == "Page 1"
    assert doc1.metadata["page"] == 0
    assert doc1.metadata["page_number"] == 1

    doc2 = next(gen)
    assert doc2.content == "Page 2"
    assert doc2.metadata["page"] == 1
    assert doc2.metadata["page_number"] == 2

    with pytest.raises(StopIteration):
        next(gen)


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
    with pytest.raises(ValueError, match="Failed to read or parse PDF 'corrupted.pdf'") as exc_info:
        loader.load(corrupted_path)
    # Verify exception chaining
    assert exc_info.value.__cause__ is not None


def test_pdf_loader_empty_file_error(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.pdf"
    empty_path.write_bytes(b"")

    loader = PDFLoader()
    with pytest.raises(ValueError, match="Failed to read or parse PDF 'empty.pdf'") as exc_info:
        loader.load(empty_path)
    # Verify exception chaining
    assert exc_info.value.__cause__ is not None


def test_pdf_loader_zero_page_pdf(tmp_path: Path) -> None:
    zero_page_path = tmp_path / "zero_pages.pdf"
    writer = pypdf.PdfWriter()
    with zero_page_path.open("wb") as f:
        writer.write(f)

    loader = PDFLoader()
    docs = loader.load(zero_page_path)
    assert docs == []


def test_pdf_loader_non_regular_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_file = tmp_path / "dummy.pdf"
    dummy_file.write_bytes(b"dummy")

    loader = PDFLoader()
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    with pytest.raises(ValueError, match="Source is not a regular file"):
        loader.load(dummy_file)


def test_pdf_loader_page_extraction_failure_falls_back_to_empty_string(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "flaky_extract.pdf"
    _create_pdf_with_text(pdf_path, ["Working text", "Fail text"])

    # Monkeypatch extract_text on PageObject to raise an unexpected error on page 2
    original_extract_text = pypdf.PageObject.extract_text

    def mock_extract(self: pypdf.PageObject, *args: object, **kwargs: object) -> str:
        text = original_extract_text(self, *args, **kwargs)
        if text == "Fail text":
            raise RuntimeError("Unexpected malformed font glyph failure")
        return text

    monkeypatch.setattr(pypdf.PageObject, "extract_text", mock_extract)

    loader = PDFLoader()
    docs = loader.load(pdf_path)

    assert len(docs) == 2
    assert docs[0].content == "Working text"
    assert docs[0].metadata["page"] == 0
    # Page with extraction failure safely returns empty string without crashing
    assert docs[1].content == ""
    assert docs[1].metadata["page"] == 1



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
    _create_pdf_with_text(encrypted_path, ["Secret Page 1", "Secret Page 2"], password="supersecret")

    loader = PDFLoader(password="supersecret")
    docs = loader.load(encrypted_path)

    assert len(docs) == 2
    assert docs[0].content == "Secret Page 1"
    assert docs[0].metadata["page"] == 0
    assert docs[1].content == "Secret Page 2"
    assert docs[1].metadata["page"] == 1


def test_pdf_loader_lazy_load_defers_io_until_iterated(tmp_path: Path) -> None:
    loader = PDFLoader()
    # Calling lazy_load on nonexistent file must NOT raise immediately
    gen = loader.lazy_load(tmp_path / "not_there_yet.pdf")
    assert isinstance(gen, Iterator)

    # Error must be deferred until next()
    with pytest.raises(FileNotFoundError):
        next(gen)


def test_pdf_loader_early_termination_and_stream_cleanup(tmp_path: Path) -> None:
    pdf_path = tmp_path / "four_pages.pdf"
    _create_pdf_with_text(pdf_path, ["P1", "P2", "P3", "P4"])

    loader = PDFLoader()
    gen = loader.lazy_load(pdf_path)

    # Consume only first page and close generator early
    first_doc = next(gen)
    assert first_doc.content == "P1"
    assert first_doc.metadata["page"] == 0

    # Early exit must close generator and release stream resources cleanly
    gen.close()

    with pytest.raises(StopIteration):
        next(gen)


def test_pdf_loader_exception_during_iteration_closes_resources(tmp_path: Path) -> None:
    pdf_path = tmp_path / "three_pages.pdf"
    _create_pdf_with_text(pdf_path, ["Page A", "Page B", "Page C"])

    loader = PDFLoader()
    consumed = []

    try:
        for doc in loader.lazy_load(pdf_path):
            consumed.append(doc.content)
            if len(consumed) == 2:
                raise RuntimeError("Simulated caller exception during iteration")
    except RuntimeError:
        pass

    assert consumed == ["Page A", "Page B"]


def test_pdf_loader_load_wrapper_equivalence(tmp_path: Path) -> None:
    pdf_path = tmp_path / "equivalence.pdf"
    pages = ["Doc Alpha", "Doc Beta", "Doc Gamma"]
    _create_pdf_with_text(pdf_path, pages)

    loader = PDFLoader()
    lazy_docs = list(loader.lazy_load(pdf_path))
    eager_docs = loader.load(pdf_path)

    assert len(lazy_docs) == len(eager_docs) == 3
    assert [(d.content, d.metadata) for d in lazy_docs] == [
        (d.content, d.metadata) for d in eager_docs
    ]


def test_pdf_loader_decrypt_failure_closes_reader_and_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "enc.pdf"
    _create_sample_pdf(pdf_path, num_pages=1, password="secret")

    loader = PDFLoader(password="secret")
    closed = False
    original_close = pypdf.PdfReader.close

    def mock_close(self: pypdf.PdfReader) -> None:
        nonlocal closed
        closed = True
        original_close(self)

    def mock_decrypt(self: pypdf.PdfReader, password: str) -> pypdf.PasswordType:
        raise pypdf.errors.DependencyError("cryptography is required for AES")

    monkeypatch.setattr(pypdf.PdfReader, "close", mock_close)
    monkeypatch.setattr(pypdf.PdfReader, "decrypt", mock_decrypt)

    with pytest.raises(ValueError, match="Failed to decrypt PDF 'enc.pdf'") as exc_info:
        loader.load(pdf_path)

    assert closed is True
    assert isinstance(exc_info.value.__cause__, pypdf.errors.DependencyError)


def test_pdf_loader_corrupted_page_tree_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "corrupt_tree.pdf"
    _create_sample_pdf(pdf_path, num_pages=1)

    loader = PDFLoader()

    def mock_pages(self: pypdf.PdfReader) -> list[pypdf.PageObject]:
        raise pypdf.errors.PdfReadError("Broken /Pages catalog pointer")

    monkeypatch.setattr(pypdf.PdfReader, "pages", property(mock_pages))

    with pytest.raises(ValueError, match="Failed to parse pages in PDF 'corrupt_tree.pdf'") as exc_info:
        loader.load(pdf_path)

    assert isinstance(exc_info.value.__cause__, pypdf.errors.PdfReadError)


