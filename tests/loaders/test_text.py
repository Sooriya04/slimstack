"""Tests for TextLoader."""

from pathlib import Path
import pytest

from slimstack.loaders import TextLoader
from slimstack.types.documents import Document


def test_text_loader_normal_loading(tmp_path: Path) -> None:
    test_file = tmp_path / "sample.txt"
    test_file.write_text("Hello, SlimStack!", encoding="utf-8")

    loader = TextLoader()
    docs = loader.load(test_file)

    assert len(docs) == 1
    assert isinstance(docs[0], Document)
    assert docs[0].content == "Hello, SlimStack!"
    assert docs[0].metadata == {"source": str(test_file)}


def test_text_loader_str_path(tmp_path: Path) -> None:
    test_file = tmp_path / "notes.md"
    test_file.write_text("# Notes\nLine 2", encoding="utf-8")

    loader = TextLoader()
    docs = loader.load(str(test_file))

    assert len(docs) == 1
    assert docs[0].content == "# Notes\nLine 2"
    assert docs[0].metadata == {"source": str(test_file)}


def test_text_loader_encoding_and_errors(tmp_path: Path) -> None:
    test_file = tmp_path / "iso.txt"
    test_file.write_bytes("café".encode("latin-1"))

    # Loading with utf-8 strict should fail
    strict_loader = TextLoader(encoding="utf-8", errors="strict")
    with pytest.raises(UnicodeDecodeError):
        strict_loader.load(test_file)

    # Loading with latin-1 should succeed
    latin_loader = TextLoader(encoding="latin-1")
    docs = latin_loader.load(test_file)
    assert docs[0].content == "café"

    # Loading with utf-8 replace should ignore error
    replace_loader = TextLoader(encoding="utf-8", errors="replace")
    docs_rep = replace_loader.load(test_file)
    assert "caf" in docs_rep[0].content


def test_text_loader_missing_file(tmp_path: Path) -> None:
    missing_file = tmp_path / "non_existent.txt"
    loader = TextLoader()

    with pytest.raises(FileNotFoundError, match="File not found"):
        loader.load(missing_file)


def test_text_loader_directory_error(tmp_path: Path) -> None:
    loader = TextLoader()

    with pytest.raises(IsADirectoryError, match="Expected a file, but found a directory"):
        loader.load(tmp_path)
