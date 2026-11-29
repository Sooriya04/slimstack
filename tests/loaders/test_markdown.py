"""Tests for MarkdownLoader."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from slimstack.loaders import MarkdownLoader
from slimstack.types.documents import Document


def test_markdown_loader_basic_load(tmp_path: Path) -> None:
    md_file = tmp_path / "simple.md"
    content = "# Hello World\n\nThis is a simple markdown file."
    md_file.write_text(content, encoding="utf-8")

    loader = MarkdownLoader()
    docs = loader.load(md_file)

    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert doc.content == content
    assert doc.metadata["source"] == str(md_file)
    assert doc.metadata["file_name"] == "simple.md"
    assert doc.metadata["size_bytes"] == len(content.encode("utf-8"))


def test_markdown_loader_lazy_load_vs_load(tmp_path: Path) -> None:
    md_file = tmp_path / "lazy.md"
    md_file.write_text("Markdown content", encoding="utf-8")

    loader = MarkdownLoader()
    gen = loader.lazy_load(md_file)
    assert isinstance(gen, Iterator)

    doc = next(gen)
    assert doc.content == "Markdown content"
    with pytest.raises(StopIteration):
        next(gen)

    doc_list = loader.load(md_file)
    assert doc_list == [doc]


def test_markdown_loader_frontmatter_extraction(tmp_path: Path) -> None:
    md_file = tmp_path / "post.md"
    content = (
        "---\n"
        "title: Getting Started with SlimStack\n"
        "author: 'Sooriya'\n"
        'category: "ai-framework"\n'
        "published: true\n"
        "draft: false\n"
        "views: 4200\n"
        "---\n"
        "# Introduction\n\n"
        "Welcome to SlimStack."
    )
    md_file.write_text(content, encoding="utf-8")

    loader = MarkdownLoader(extract_frontmatter=True)
    docs = loader.load(md_file)

    assert len(docs) == 1
    doc = docs[0]
    assert doc.content == "# Introduction\n\nWelcome to SlimStack."
    assert doc.metadata["title"] == "Getting Started with SlimStack"
    assert doc.metadata["author"] == "Sooriya"
    assert doc.metadata["category"] == "ai-framework"
    assert doc.metadata["published"] is True
    assert doc.metadata["draft"] is False
    assert doc.metadata["views"] == 4200


def test_markdown_loader_disable_frontmatter_extraction(tmp_path: Path) -> None:
    md_file = tmp_path / "raw_frontmatter.md"
    content = "---\ntitle: Raw\n---\nBody text"
    md_file.write_text(content, encoding="utf-8")

    loader = MarkdownLoader(extract_frontmatter=False)
    docs = loader.load(md_file)

    assert len(docs) == 1
    assert docs[0].content == content
    assert "title" not in docs[0].metadata


def test_markdown_loader_horizontal_rule_not_frontmatter(tmp_path: Path) -> None:
    md_file = tmp_path / "rules.md"
    content = "Paragraph before rule\n\n---\n\nParagraph after rule"
    md_file.write_text(content, encoding="utf-8")

    loader = MarkdownLoader(extract_frontmatter=True)
    docs = loader.load(md_file)

    assert len(docs) == 1
    assert docs[0].content == content


def test_markdown_loader_unclosed_frontmatter(tmp_path: Path) -> None:
    md_file = tmp_path / "unclosed.md"
    content = "---\ntitle: Unclosed\nNo closing line here"
    md_file.write_text(content, encoding="utf-8")

    loader = MarkdownLoader(extract_frontmatter=True)
    docs = loader.load(md_file)

    assert len(docs) == 1
    assert docs[0].content == content
    assert "title" not in docs[0].metadata


def test_markdown_loader_split_by_headers(tmp_path: Path) -> None:
    md_file = tmp_path / "sections.md"
    content = (
        "Introductory preamble text.\n\n"
        "# Section 1\n"
        "This is content under section 1.\n\n"
        "## Section 1.1\n"
        "Deeper subsection content.\n\n"
        "### Section 1.1.1 ###\n"
        "Deepest leaf content.\n\n"
        "# Section 2\n"
        "Final section content."
    )
    md_file.write_text(content, encoding="utf-8")

    loader = MarkdownLoader(split_by_headers=True)
    docs = loader.load(md_file)

    assert len(docs) == 5

    # Preamble
    assert docs[0].content == "Introductory preamble text."
    assert "header" not in docs[0].metadata

    # Section 1
    assert docs[1].content == "This is content under section 1."
    assert docs[1].metadata["header"] == "Section 1"
    assert docs[1].metadata["header_level"] == 1

    # Section 1.1
    assert docs[2].content == "Deeper subsection content."
    assert docs[2].metadata["header"] == "Section 1.1"
    assert docs[2].metadata["header_level"] == 2

    # Section 1.1.1
    assert docs[3].content == "Deepest leaf content."
    assert docs[3].metadata["header"] == "Section 1.1.1"
    assert docs[3].metadata["header_level"] == 3

    # Section 2
    assert docs[4].content == "Final section content."
    assert docs[4].metadata["header"] == "Section 2"
    assert docs[4].metadata["header_level"] == 1


def test_markdown_loader_code_blocks_ignore_hashes(tmp_path: Path) -> None:
    md_file = tmp_path / "code_block.md"
    content = (
        "# Python Guide\n\n"
        "```python\n"
        "# This is a python comment, NOT a markdown heading\n"
        "def hello():\n"
        "    ## Another comment\n"
        "    return 42\n"
        "```\n\n"
        "## Next Section\n"
        "More docs."
    )
    md_file.write_text(content, encoding="utf-8")

    loader = MarkdownLoader(split_by_headers=True)
    docs = loader.load(md_file)

    assert len(docs) == 2
    assert docs[0].metadata["header"] == "Python Guide"
    assert docs[0].metadata["header_level"] == 1
    assert "# This is a python comment, NOT a markdown heading" in docs[0].content

    assert docs[1].metadata["header"] == "Next Section"
    assert docs[1].metadata["header_level"] == 2
    assert docs[1].content == "More docs."


def test_markdown_loader_tilde_code_blocks_ignore_hashes(tmp_path: Path) -> None:
    md_file = tmp_path / "tilde_code.md"
    content = (
        "# Shell Guide\n\n"
        "~~~bash\n"
        "# Echo command\n"
        "echo 'hi'\n"
        "~~~\n\n"
        "# Followup\n"
        "All done."
    )
    md_file.write_text(content, encoding="utf-8")

    loader = MarkdownLoader(split_by_headers=True)
    docs = loader.load(md_file)

    assert len(docs) == 2
    assert docs[0].metadata["header"] == "Shell Guide"
    assert "# Echo command" in docs[0].content
    assert docs[1].metadata["header"] == "Followup"


def test_markdown_loader_frontmatter_and_headers_combined(tmp_path: Path) -> None:
    md_file = tmp_path / "combined.md"
    content = (
        "---\n"
        "title: Architecture\n"
        "version: 1\n"
        "---\n"
        "# Overview\n"
        "Overview text.\n\n"
        "# Components\n"
        "Components text."
    )
    md_file.write_text(content, encoding="utf-8")

    loader = MarkdownLoader(extract_frontmatter=True, split_by_headers=True)
    docs = loader.load(md_file)

    assert len(docs) == 2
    for doc in docs:
        assert doc.metadata["title"] == "Architecture"
        assert doc.metadata["version"] == 1
        assert doc.metadata["file_name"] == "combined.md"

    assert docs[0].metadata["header"] == "Overview"
    assert docs[0].content == "Overview text."
    assert docs[1].metadata["header"] == "Components"
    assert docs[1].content == "Components text."


def test_markdown_loader_consecutive_headers(tmp_path: Path) -> None:
    md_file = tmp_path / "consecutive.md"
    content = "# Chapter 1\n## Section 1.1\nContent under 1.1"
    md_file.write_text(content, encoding="utf-8")

    loader = MarkdownLoader(split_by_headers=True)
    docs = loader.load(md_file)

    assert len(docs) == 2
    assert docs[0].metadata["header"] == "Chapter 1"
    assert docs[0].content == ""
    assert docs[1].metadata["header"] == "Section 1.1"
    assert docs[1].content == "Content under 1.1"


def test_markdown_loader_utf8_bom_removal(tmp_path: Path) -> None:
    md_file = tmp_path / "bom.md"
    raw = b"\xef\xbb\xbf# BOM Heading\nBody text"
    md_file.write_bytes(raw)

    loader = MarkdownLoader(split_by_headers=True)
    docs = loader.load(md_file)

    assert len(docs) == 1
    assert docs[0].metadata["header"] == "BOM Heading"
    assert docs[0].content == "Body text"


def test_markdown_loader_size_guard(tmp_path: Path) -> None:
    md_file = tmp_path / "large.md"
    md_file.write_text("# Title\n" + "x" * 500, encoding="utf-8")

    # Allowed size
    docs = MarkdownLoader(max_bytes=1000).load(md_file)
    assert len(docs) == 1

    # Exceeded size
    with pytest.raises(ValueError, match="exceeds max_bytes limit"):
        MarkdownLoader(max_bytes=100).load(md_file)


def test_markdown_loader_negative_max_bytes_raises() -> None:
    with pytest.raises(ValueError, match="max_bytes cannot be negative"):
        MarkdownLoader(max_bytes=-1)


def test_markdown_loader_missing_and_dir_errors(tmp_path: Path) -> None:
    loader = MarkdownLoader()

    with pytest.raises(FileNotFoundError):
        loader.load(tmp_path / "does_not_exist.md")

    sub_dir = tmp_path / "my_dir"
    sub_dir.mkdir()
    with pytest.raises(IsADirectoryError):
        loader.load(sub_dir)


def test_markdown_loader_empty_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.md"
    empty_file.write_text("", encoding="utf-8")

    docs = MarkdownLoader(split_by_headers=True).load(empty_file)
    assert len(docs) == 1
    assert docs[0].content == ""
