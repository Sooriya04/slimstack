"""Tests for TextLoader."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest

from slimstack.loaders import TextLoader
from slimstack.types.documents import Document


def test_text_loader_lazy_load_vs_load(tmp_path: Path) -> None:
    test_file = tmp_path / "sample.txt"
    test_file.write_text("Hello, Lazy Loading!", encoding="utf-8")

    loader = TextLoader()

    # lazy_load returns an iterator yielding Document instances
    gen = loader.lazy_load(test_file)
    assert isinstance(gen, Iterator)
    first_doc = next(gen)
    assert isinstance(first_doc, Document)
    assert first_doc.content == "Hello, Lazy Loading!"
    assert first_doc.metadata == {"source": str(test_file)}

    with pytest.raises(StopIteration):
        next(gen)

    # load returns a list wrapping lazy_load
    doc_list = loader.load(test_file)
    assert isinstance(doc_list, list)
    assert len(doc_list) == 1
    assert doc_list[0] == first_doc


def test_text_loader_str_source_input(tmp_path: Path) -> None:
    test_file = tmp_path / "str_path.txt"
    test_file.write_text("String path support", encoding="utf-8")

    loader = TextLoader()
    docs = loader.load(str(test_file))
    assert len(docs) == 1
    assert docs[0].content == "String path support"
    assert docs[0].metadata == {"source": str(test_file)}


def test_text_loader_missing_file_error(tmp_path: Path) -> None:
    missing_file = tmp_path / "does_not_exist.txt"
    loader = TextLoader()

    with pytest.raises(FileNotFoundError) as exc_info:
        loader.load(missing_file)

    assert str(missing_file) in str(exc_info.value)


def test_text_loader_directory_error(tmp_path: Path) -> None:
    loader = TextLoader()

    with pytest.raises(IsADirectoryError) as exc_info:
        loader.load(tmp_path)

    assert str(tmp_path) in str(exc_info.value)


def test_text_loader_non_regular_file_error(tmp_path: Path) -> None:
    fake_special = tmp_path / "special_dev"
    fake_special.touch()
    loader = TextLoader()

    with patch.object(Path, "is_file", return_value=False):
        with pytest.raises(ValueError) as exc_info:
            loader.load(fake_special)

        assert "not a regular file" in str(exc_info.value)
        assert str(fake_special) in str(exc_info.value)


def test_text_loader_unicode_decode_error_context(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_bytes.txt"
    bad_file.write_bytes(b"\x80\x81\x82 invalid utf-8")

    loader = TextLoader(encoding="utf-8", errors="strict")

    with pytest.raises(ValueError) as exc_info:
        loader.load(bad_file)

    # Error message must include file name (path.name) and self.encoding
    error_message = str(exc_info.value)
    assert bad_file.name in error_message
    assert "utf-8" in error_message
    assert isinstance(exc_info.value.__cause__, UnicodeDecodeError)


def test_text_loader_errors_replace_mode(tmp_path: Path) -> None:
    bad_file = tmp_path / "replace_bytes.txt"
    bad_file.write_bytes(b"hello \x80 world")

    loader = TextLoader(encoding="utf-8", errors="replace")
    docs = loader.load(bad_file)

    assert len(docs) == 1
    assert "hello \ufffd world" in docs[0].content
    assert docs[0].metadata == {"source": str(bad_file)}
