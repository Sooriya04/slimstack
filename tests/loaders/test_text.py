"""Tests for TextLoader."""

import os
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
    assert first_doc.metadata == {
        "source": str(test_file),
        "file_name": test_file.name,
        "size_bytes": test_file.stat().st_size,
    }

    with pytest.raises(StopIteration):
        next(gen)

    # load returns a list wrapping lazy_load
    doc_list = loader.load(test_file)
    assert isinstance(doc_list, list)
    assert len(doc_list) == 1
    assert doc_list[0].content == first_doc.content
    assert doc_list[0].metadata == first_doc.metadata


def test_text_loader_str_source_input(tmp_path: Path) -> None:
    test_file = tmp_path / "str_path.txt"
    test_file.write_text("String path support", encoding="utf-8")

    loader = TextLoader()
    docs = loader.load(str(test_file))
    assert len(docs) == 1
    assert docs[0].content == "String path support"
    assert docs[0].metadata == {
        "source": str(test_file),
        "file_name": "str_path.txt",
        "size_bytes": test_file.stat().st_size,
    }


def test_text_loader_bom_removal_with_default_encoding(tmp_path: Path) -> None:
    test_file = tmp_path / "bom_sample.txt"
    test_file.write_bytes(b"\xef\xbb\xbfLeading BOM content")

    loader = TextLoader()  # defaults to utf-8-sig
    docs = loader.load(test_file)
    assert len(docs) == 1
    assert docs[0].content == "Leading BOM content"
    assert "\ufeff" not in docs[0].content
    assert docs[0].metadata["file_name"] == "bom_sample.txt"
    assert docs[0].metadata["size_bytes"] == len(b"\xef\xbb\xbfLeading BOM content")


def test_text_loader_metadata_fields(tmp_path: Path) -> None:
    test_file = tmp_path / "metadata_test.md"
    content = "# Document Header\nSample body line."
    test_file.write_text(content, encoding="utf-8")

    loader = TextLoader()
    docs = loader.load(test_file)
    assert len(docs) == 1

    expected_metadata = {
        "source": str(test_file),
        "file_name": "metadata_test.md",
        "size_bytes": test_file.stat().st_size,
    }
    assert docs[0].metadata == expected_metadata


def test_text_loader_max_bytes_passing(tmp_path: Path) -> None:
    test_file = tmp_path / "within_limit.txt"
    test_file.write_text("1234567890", encoding="utf-8")  # 10 bytes

    # 1. max_bytes is None (no guard)
    loader_none = TextLoader(max_bytes=None)
    assert len(loader_none.load(test_file)) == 1

    # 2. size < max_bytes
    loader_generous = TextLoader(max_bytes=100)
    assert len(loader_generous.load(test_file)) == 1

    # 3. size == max_bytes (boundary condition)
    loader_exact = TextLoader(max_bytes=10)
    assert len(loader_exact.load(test_file)) == 1


def test_text_loader_max_bytes_exceeded_raises_value_error(tmp_path: Path) -> None:
    test_file = tmp_path / "too_large.txt"
    test_file.write_text("A" * 100, encoding="utf-8")  # 100 bytes

    loader = TextLoader(max_bytes=50)

    with pytest.raises(ValueError) as exc_info:
        loader.load(test_file)

    err_msg = str(exc_info.value)
    assert str(test_file) in err_msg
    assert "100" in err_msg
    assert "50" in err_msg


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
    assert docs[0].metadata["source"] == str(bad_file)
    assert docs[0].metadata["file_name"] == "replace_bytes.txt"
    assert docs[0].metadata["size_bytes"] == len(b"hello \x80 world")


def test_text_loader_lazy_load_defers_io_until_iterated(tmp_path: Path) -> None:
    loader = TextLoader()
    deferred_file = tmp_path / "created_later.txt"

    gen = loader.lazy_load(deferred_file)
    assert isinstance(gen, Iterator)

    deferred_file.write_text("Deferred content", encoding="utf-8")
    doc = next(gen)
    assert doc.content == "Deferred content"
    assert doc.metadata == {
        "source": str(deferred_file),
        "file_name": "created_later.txt",
        "size_bytes": deferred_file.stat().st_size,
    }

    still_missing = tmp_path / "still_missing.txt"
    missing_gen = loader.lazy_load(still_missing)
    with pytest.raises(FileNotFoundError):
        next(missing_gen)


def test_text_loader_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.touch()

    docs = TextLoader().load(empty)
    assert len(docs) == 1
    assert docs[0].content == ""
    assert docs[0].metadata == {
        "source": str(empty),
        "file_name": "empty.txt",
        "size_bytes": 0,
    }


def test_text_loader_symlinks(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("Symlinked content", encoding="utf-8")

    valid_link = tmp_path / "valid_link.txt"
    broken_link = tmp_path / "broken_link.txt"
    try:
        valid_link.symlink_to(target)
        broken_link.symlink_to(tmp_path / "missing_target.txt")
    except OSError as exc:
        pytest.skip(f"Symlinks not supported in this environment: {exc}")

    loader = TextLoader()
    docs = loader.load(valid_link)
    assert len(docs) == 1
    assert docs[0].content == "Symlinked content"
    assert docs[0].metadata == {
        "source": str(valid_link),
        "file_name": "valid_link.txt",
        "size_bytes": target.stat().st_size,
    }

    assert broken_link.is_symlink()
    assert not broken_link.exists()
    with pytest.raises(FileNotFoundError):
        loader.load(broken_link)


@pytest.mark.parametrize(
    ("raw", "encoding", "expected"),
    [
        (b"\xef\xbb\xbfhello", "utf-8", "\ufeffhello"),
        (b"\xef\xbb\xbfhello", "utf-8-sig", "hello"),
        (b"caf\xe9", "latin-1", "café"),
    ],
)
def test_text_loader_encoding_and_bom(
    tmp_path: Path, raw: bytes, encoding: str, expected: str
) -> None:
    test_file = tmp_path / "encoded.txt"
    test_file.write_bytes(raw)

    docs = TextLoader(encoding=encoding).load(test_file)
    assert len(docs) == 1
    assert docs[0].content == expected


def test_text_loader_permission_and_invalid_encoding(tmp_path: Path) -> None:
    test_file = tmp_path / "sample.txt"
    test_file.write_text("hello", encoding="utf-8")

    with pytest.raises(LookupError):
        TextLoader(encoding="not-an-encoding").load(test_file)

    if os.name == "posix" and os.geteuid() != 0:
        restricted = tmp_path / "restricted.txt"
        restricted.write_text("secret", encoding="utf-8")
        restricted.chmod(0o000)
        try:
            with pytest.raises(PermissionError):
                TextLoader().load(restricted)
        finally:
            restricted.chmod(0o644)


def test_text_loader_negative_max_bytes_raises() -> None:
    with pytest.raises(ValueError, match="max_bytes cannot be negative"):
        TextLoader(max_bytes=-1)
    with pytest.raises(ValueError, match="max_bytes cannot be negative"):
        TextLoader(max_bytes=-100)

