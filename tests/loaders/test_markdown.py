"""Tests for MarkdownLoader focusing on exact verbatim content preservation."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from slimstack.loaders import MarkdownLoader, TextLoader
from slimstack.types.documents import Document


def test_markdown_loader_inherits_text_loader() -> None:
    assert issubclass(MarkdownLoader, TextLoader)
    loader = MarkdownLoader()
    assert isinstance(loader, TextLoader)


def test_markdown_loader_lazy_load_vs_load(tmp_path: Path) -> None:
    md_file = tmp_path / "sample.md"
    content = "# Heading 1\n\nContent here."
    md_file.write_text(content, encoding="utf-8", newline="\n")

    loader = MarkdownLoader()
    gen = loader.lazy_load(md_file)
    assert isinstance(gen, Iterator)

    doc = next(gen)
    assert isinstance(doc, Document)
    assert doc.content == content
    assert doc.metadata == {
        "source": str(md_file),
        "file_name": "sample.md",
        "size_bytes": len(content.encode("utf-8")),
    }

    with pytest.raises(StopIteration):
        next(gen)

    doc_list = loader.load(md_file)
    assert len(doc_list) == 1
    assert doc_list[0].content == doc.content
    assert doc_list[0].metadata == doc.metadata


def test_markdown_loader_preserves_crlf_newlines(tmp_path: Path) -> None:
    md_file = tmp_path / "crlf.md"
    # Write explicit CRLF line endings
    raw_bytes = b"# CRLF Title\r\n\r\nFirst line.\r\nSecond line.\r\n"
    md_file.write_bytes(raw_bytes)

    loader = MarkdownLoader()
    docs = loader.load(md_file)

    assert len(docs) == 1
    # CRLF must NOT be normalized to LF (\n)
    assert "\r\n" in docs[0].content
    assert docs[0].content == "# CRLF Title\r\n\r\nFirst line.\r\nSecond line.\r\n"
    assert docs[0].metadata["size_bytes"] == len(raw_bytes)


def test_markdown_loader_preserves_mixed_newlines(tmp_path: Path) -> None:
    md_file = tmp_path / "mixed.md"
    raw_bytes = b"Line 1\nLine 2\r\nLine 3\rLine 4\n"
    md_file.write_bytes(raw_bytes)

    loader = MarkdownLoader()
    docs = loader.load(md_file)

    assert len(docs) == 1
    assert docs[0].content == "Line 1\nLine 2\r\nLine 3\rLine 4\n"


def test_markdown_loader_preserves_frontmatter_verbatim(tmp_path: Path) -> None:
    md_file = tmp_path / "post.md"
    content = (
        "---\n"
        "title: My Post\n"
        "author: Sooriya\n"
        "tags: [ai, python]\n"
        "---\n\n"
        "# Content Title\n\n"
        "Article body text."
    )
    md_file.write_text(content, encoding="utf-8", newline="\n")

    loader = MarkdownLoader()
    docs = loader.load(md_file)

    assert len(docs) == 1
    # Frontmatter must be preserved in content verbatim without stripping
    assert docs[0].content == content
    assert docs[0].content.startswith("---\ntitle: My Post\n")


def test_markdown_loader_preserves_markdown_syntax_and_code_blocks(tmp_path: Path) -> None:
    md_file = tmp_path / "complex.md"
    content = (
        "# Main Heading\n\n"
        "## Subheading\n\n"
        "- Item 1\n"
        "  - Nested item\n"
        "- Item 2\n\n"
        "| Header 1 | Header 2 |\n"
        "| -------- | -------- |\n"
        "| Cell 1   | Cell 2   |\n\n"
        "```python\n"
        "# This is a python comment inside a code block\n"
        "def hello():\n"
        "    return 'world'\n"
        "```\n\n"
        "~~~bash\n"
        "# Tilde code fence\n"
        "echo 123\n"
        "~~~\n\n"
        "> Blockquote text\n\n"
        "Visit [Google](https://google.com) or check `inline_code()`.\n"
    )
    md_file.write_text(content, encoding="utf-8", newline="\n")

    loader = MarkdownLoader()
    docs = loader.load(md_file)

    assert len(docs) == 1
    # Entire complex markdown document must be preserved without parsing or alterations
    assert docs[0].content == content


def test_markdown_loader_preserves_blank_lines(tmp_path: Path) -> None:
    md_file = tmp_path / "spacing.md"
    content = "# Title\n\n\n\nParagraph after 3 blank lines.\n\n\n"
    md_file.write_text(content, encoding="utf-8", newline="\n")

    loader = MarkdownLoader()
    docs = loader.load(md_file)

    assert len(docs) == 1
    assert docs[0].content == content


def test_markdown_loader_utf8_bom_removal(tmp_path: Path) -> None:
    md_file = tmp_path / "bom.md"
    raw_bytes = b"\xef\xbb\xbf# BOM Title\n\nBody after BOM."
    md_file.write_bytes(raw_bytes)

    loader = MarkdownLoader()
    docs = loader.load(md_file)

    assert len(docs) == 1
    # BOM signature must be stripped automatically by utf-8-sig
    assert not docs[0].content.startswith("\ufeff")
    assert docs[0].content == "# BOM Title\n\nBody after BOM."
    assert docs[0].metadata["size_bytes"] == len(raw_bytes)


def test_markdown_loader_empty_file(tmp_path: Path) -> None:
    md_file = tmp_path / "empty.md"
    md_file.write_text("", encoding="utf-8", newline="\n")

    loader = MarkdownLoader()
    docs = loader.load(md_file)

    assert len(docs) == 1
    assert docs[0].content == ""
    assert docs[0].metadata["size_bytes"] == 0


def test_markdown_loader_max_bytes_protection(tmp_path: Path) -> None:
    md_file = tmp_path / "sized.md"
    md_file.write_text("# Title\n" + ("x" * 200), encoding="utf-8", newline="\n")

    # Under limit succeeds
    docs = MarkdownLoader(max_bytes=1000).load(md_file)
    assert len(docs) == 1

    # Over limit raises descriptive ValueError
    with pytest.raises(ValueError, match="exceeds max_bytes limit"):
        MarkdownLoader(max_bytes=50).load(md_file)

    # Negative limit raises ValueError on init
    with pytest.raises(ValueError, match="max_bytes cannot be negative"):
        MarkdownLoader(max_bytes=-1)


def test_markdown_loader_file_validation_errors(tmp_path: Path) -> None:
    loader = MarkdownLoader()

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="File not found"):
        loader.load(tmp_path / "nonexistent.md")

    # Directory raises IsADirectoryError
    sub_dir = tmp_path / "sub_folder"
    sub_dir.mkdir()
    with pytest.raises(IsADirectoryError, match="Expected a regular file"):
        loader.load(sub_dir)


def test_markdown_loader_encoding_error_handling(tmp_path: Path) -> None:
    md_file = tmp_path / "bad_bytes.md"
    md_file.write_bytes(b"# Invalid UTF-8 \xff\xfe bytes")

    # Strict mode raises contextual ValueError chained to UnicodeDecodeError
    strict_loader = MarkdownLoader(encoding="utf-8", errors="strict")
    with pytest.raises(ValueError, match="Failed to decode 'bad_bytes.md' using encoding 'utf-8'"):
        strict_loader.load(md_file)

    # Replace mode inserts replacement characters without failing
    replace_loader = MarkdownLoader(encoding="utf-8", errors="replace")
    docs = replace_loader.load(md_file)
    assert len(docs) == 1
    assert "\ufffd" in docs[0].content


def test_markdown_loader_public_api_imports() -> None:
    # Test both flat root and loaders package exports
    from slimstack import MarkdownLoader as RootML
    from slimstack.loaders import MarkdownLoader as LoaderML

    assert RootML is MarkdownLoader
    assert LoaderML is MarkdownLoader


def test_markdown_loader_init_configuration() -> None:
    loader = MarkdownLoader(encoding="latin-1", errors="ignore", max_bytes=5000)
    assert loader.encoding == "latin-1"
    assert loader.errors == "ignore"
    assert loader.max_bytes == 5000


def test_markdown_loader_pure_cr_newlines(tmp_path: Path) -> None:
    md_file = tmp_path / "mac_cr.md"
    raw_bytes = b"# Heading 1\rLine 2\rLine 3\r"
    md_file.write_bytes(raw_bytes)

    loader = MarkdownLoader()
    docs = loader.load(md_file)
    assert len(docs) == 1
    assert docs[0].content == "# Heading 1\rLine 2\rLine 3\r"

