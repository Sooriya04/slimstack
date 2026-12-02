"""Tests for MarkdownChunker."""

import pytest

import slimstack
from slimstack.chunkers import Chunker, MarkdownChunker
from slimstack.types import Chunk, Document


def test_markdown_chunker_protocol_and_exports() -> None:
    chunker = MarkdownChunker()
    assert isinstance(chunker, Chunker)
    assert slimstack.MarkdownChunker is MarkdownChunker
    assert "MarkdownChunker" in slimstack.__all__


def test_heading_hierarchy_and_breadcrumbs() -> None:
    content = (
        "Intro without heading.\n\n"
        "# Chapter 1\n"
        "Chapter 1 body.\n\n"
        "## Section 1.1\n"
        "Section 1.1 body.\n\n"
        "### Subsection 1.1.1\n"
        "Subsection body.\n\n"
        "## Section 1.2\n"
        "Section 1.2 body.\n\n"
        "# Chapter 2\n"
        "Chapter 2 body.\n"
    )
    doc = Document(content=content, metadata={"source": "book.md"})
    chunks = MarkdownChunker(chunk_size=200, chunk_overlap=0).chunk(doc)

    assert len(chunks) == 6
    assert "h1" not in chunks[0].metadata
    assert chunks[0].content.startswith("Intro without heading.")

    assert chunks[1].metadata["h1"] == "Chapter 1"
    assert "h2" not in chunks[1].metadata

    assert chunks[2].metadata["h1"] == "Chapter 1"
    assert chunks[2].metadata["h2"] == "Section 1.1"
    assert "h3" not in chunks[2].metadata

    assert chunks[3].metadata["h1"] == "Chapter 1"
    assert chunks[3].metadata["h2"] == "Section 1.1"
    assert chunks[3].metadata["h3"] == "Subsection 1.1.1"

    # H2 resets H3
    assert chunks[4].metadata["h1"] == "Chapter 1"
    assert chunks[4].metadata["h2"] == "Section 1.2"
    assert "h3" not in chunks[4].metadata

    # H1 resets H2 and H3
    assert chunks[5].metadata["h1"] == "Chapter 2"
    assert "h2" not in chunks[5].metadata
    assert "h3" not in chunks[5].metadata

    for idx, chunk in enumerate(chunks):
        s, e = chunk.metadata["start_char"], chunk.metadata["end_char"]
        assert chunk.doc_id == doc.id
        assert chunk.metadata["source"] == "book.md"
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.content == doc.content[s:e]


def test_fenced_code_blocks_protect_headings() -> None:
    content = (
        "# Real Heading\n\n"
        "```python\n"
        "# Not a heading in python\n"
        "def foo():\n"
        "    pass\n"
        "```\n\n"
        "~~~bash\n"
        "## Not a heading in bash\n"
        "echo 'hi'\n"
        "~~~\n\n"
        "#### Level 4 stays in section\n"
        "## Second Real Heading\n"
        "Done.\n"
    )
    doc = Document(content=content)
    chunks = MarkdownChunker(chunk_size=500, chunk_overlap=0).chunk(doc)

    assert len(chunks) == 2
    assert chunks[0].metadata["h1"] == "Real Heading"
    assert "# Not a heading in python" in chunks[0].content
    assert "## Not a heading in bash" in chunks[0].content
    assert chunks[1].metadata["h1"] == "Real Heading"
    assert chunks[1].metadata["h2"] == "Second Real Heading"


def test_unclosed_code_fence_does_not_parse_headings() -> None:
    content = (
        "# Top\n"
        "```javascript\n"
        "## Inside unclosed fence\n"
        "const x = 1;\n"
    )
    doc = Document(content=content)
    chunks = MarkdownChunker(chunk_size=500, chunk_overlap=0).chunk(doc)

    assert len(chunks) == 1
    assert chunks[0].metadata["h1"] == "Top"
    assert "h2" not in chunks[0].metadata
    assert "## Inside unclosed fence" in chunks[0].content


def test_consecutive_headings_empty_sections_and_unicode() -> None:
    content = (
        "# H1 Title\n"
        "## H2 Title\n"
        "### H3 Café 🚀\n"
        "Unicode body: 日本語テスト.\n"
    )
    doc = Document(content=content)
    chunks = MarkdownChunker(chunk_size=500, chunk_overlap=0).chunk(doc)

    assert len(chunks) == 3
    assert chunks[0].content.strip() == "# H1 Title"
    assert chunks[1].content.strip() == "## H2 Title"
    assert chunks[2].metadata["h1"] == "H1 Title"
    assert chunks[2].metadata["h2"] == "H2 Title"
    assert chunks[2].metadata["h3"] == "H3 Café 🚀"
    for chunk in chunks:
        s, e = chunk.metadata["start_char"], chunk.metadata["end_char"]
        assert chunk.content == doc.content[s:e]


def test_large_section_splits_with_overlap_and_preserves_breadcrumbs() -> None:
    body = " ".join(f"word{i}" for i in range(40))
    content = f"# Big Section\n## Sub\n{body}"
    doc = Document(content=content, metadata={"doc": "large"})
    chunks = MarkdownChunker(chunk_size=40, chunk_overlap=10).chunk(doc)

    assert len(chunks) > 2
    for idx, chunk in enumerate(chunks):
        s, e = chunk.metadata["start_char"], chunk.metadata["end_char"]
        assert chunk.doc_id == doc.id
        assert chunk.metadata["doc"] == "large"
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["h1"] == "Big Section"
        assert chunk.content == doc.content[s:e]
        assert len(chunk.content) <= 40


def test_empty_document_and_reserved_metadata_keys() -> None:
    chunker = MarkdownChunker()
    assert chunker.chunk(Document(content="   \n\t  ")) == []

    with pytest.raises(ValueError, match="reserved chunker keys"):
        chunker.chunk(Document(content="# Hi", metadata={"start_char": 0}))


def test_stale_heading_metadata_cleared_per_section() -> None:
    doc = Document(
        content="# Fresh H1\nBody text.",
        metadata={"source": "doc.md", "h2": "stale-h2", "h3": "stale-h3"},
    )
    chunks = MarkdownChunker(chunk_size=200, chunk_overlap=0).chunk(doc)

    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "doc.md"
    assert chunks[0].metadata["h1"] == "Fresh H1"
    assert "h2" not in chunks[0].metadata
    assert "h3" not in chunks[0].metadata
