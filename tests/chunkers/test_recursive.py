"""Tests for RecursiveTextChunker."""

import pytest

import slimstack
from slimstack.chunkers import Chunker, RecursiveTextChunker
from slimstack.types import Chunk, Document


def test_defaults_and_validation() -> None:
    chunker = RecursiveTextChunker()
    assert chunker.chunk_size == 800
    assert chunker.chunk_overlap == 120
    assert chunker.separators == ("\n\n", "\n", ". ", " ")
    assert slimstack.RecursiveTextChunker is RecursiveTextChunker

    with pytest.raises(ValueError, match="chunk_size"):
        RecursiveTextChunker(chunk_size=0)
    with pytest.raises(ValueError, match="chunk_overlap"):
        RecursiveTextChunker(chunk_size=10, chunk_overlap=-1)
    with pytest.raises(ValueError, match="chunk_overlap"):
        RecursiveTextChunker(chunk_size=10, chunk_overlap=10)


def test_separator_priority_prefers_paragraph_boundaries() -> None:
    text = "Para one line.\nStill para one.\n\nPara two line.\nStill para two."
    chunker = RecursiveTextChunker(chunk_size=35, chunk_overlap=0)
    chunks = chunker.split_text(text)

    assert chunks == [
        "Para one line.\nStill para one.",
        "Para two line.\nStill para two.",
    ]


def test_recursive_fallback_to_smaller_separators() -> None:
    # First paragraph fits; second has no '\n\n' or '\n' and must fall back to '. ' then ' '
    text = "Short intro.\n\nFirst sentence here. Second sentence here. Third_word_is_long."
    chunker = RecursiveTextChunker(chunk_size=25, chunk_overlap=0)
    chunks = chunker.split_text(text)

    assert len(chunks) >= 3
    assert all(len(c) <= 25 for c in chunks)
    assert chunks[0] == "Short intro."


def test_chunk_size_limits_and_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(40))
    chunker = RecursiveTextChunker(chunk_size=30, chunk_overlap=10)
    chunks = chunker.split_text(text)

    assert len(chunks) > 1
    assert all(len(c) <= 30 for c in chunks)
    # Consecutive chunks should share overlapping words
    assert any(word in chunks[1] for word in chunks[0].split())


def test_multiple_documents_processed_independently() -> None:
    doc1 = Document(id="doc-1", content="Alpha paragraph.\n\nBeta paragraph.", metadata={"src": "a.txt"})
    doc2 = Document(id="doc-2", content="Gamma content.", metadata={"src": "b.txt"})

    chunker = RecursiveTextChunker(chunk_size=20, chunk_overlap=0)
    chunks = chunker.chunk([doc1, doc2])

    assert all(isinstance(c, Chunk) for c in chunks)
    doc1_chunks = [c for c in chunks if c.doc_id == "doc-1"]
    doc2_chunks = [c for c in chunks if c.doc_id == "doc-2"]

    assert [c.content for c in doc1_chunks] == ["Alpha paragraph.", "Beta paragraph."]
    assert [c.content for c in doc2_chunks] == ["Gamma content."]
    assert len({c.id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("content", ["", "   ", "\n\n\t  "])
def test_empty_and_whitespace_only_documents(content: str) -> None:
    doc = Document(content=content)
    chunker = RecursiveTextChunker(chunk_size=50, chunk_overlap=10)
    assert chunker.chunk(doc) == []


def test_oversized_indivisible_segment() -> None:
    doc = Document(content="a" * 25)
    chunker = RecursiveTextChunker(chunk_size=10, chunk_overlap=2)
    chunks = chunker.chunk(doc)

    assert [c.content for c in chunks] == [
        "a" * 10,
        "a" * 10,
        "a" * 9,
        "a",
    ]
    assert all(len(c.content) <= 10 for c in chunks)


def test_metadata_preservation_and_isolation() -> None:
    parent_meta = {"source": "guide.md", "page": 1}
    doc = Document(content="Hello world from SlimStack.", metadata=parent_meta)
    chunker = RecursiveTextChunker(chunk_size=100, chunk_overlap=0)

    chunks = chunker.chunk(doc)
    assert len(chunks) == 1
    assert chunks[0].doc_id == doc.id
    assert chunks[0].metadata["source"] == "guide.md"
    assert chunks[0].metadata["page"] == 1
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["start_char"] == 0
    assert chunks[0].metadata["end_char"] == len(doc.content)

    chunks[0].metadata["custom"] = "x"
    assert "custom" not in doc.metadata
    assert "custom" not in parent_meta


@pytest.mark.parametrize(
    ("content", "chunk_size", "chunk_overlap"),
    [
        ("Short doc.", 100, 20),
        ("Para one.\n\nPara two.\n\nPara three.", 22, 10),
        ("First sentence. Second sentence. Third sentence. Fourth sentence.", 35, 16),
        (" ".join(f"w{i}" for i in range(30)), 25, 8),
        ("x" * 27, 10, 3),
    ],
)
def test_character_offsets_invariant_and_ordering(
    content: str, chunk_size: int, chunk_overlap: int
) -> None:
    doc = Document(content=content, metadata={"tag": "v1"})
    chunker = RecursiveTextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = chunker.chunk(doc)

    assert len(chunks) >= 1
    for expected_idx, chunk in enumerate(chunks):
        start = chunk.metadata["start_char"]
        end = chunk.metadata["end_char"]
        assert chunk.doc_id == doc.id
        assert chunk.metadata["chunk_index"] == expected_idx
        assert 0 <= start < end <= len(doc.content)
        assert chunk.content == doc.content[start:end]
        assert len(chunk.content) <= chunk_size


def test_overlapping_boundaries_across_chunks() -> None:
    doc = Document(content="alpha beta gamma delta epsilon zeta")
    chunker = RecursiveTextChunker(chunk_size=18, chunk_overlap=8)
    chunks = chunker.chunk(doc)

    assert len(chunks) >= 2
    has_overlap = any(
        chunks[i + 1].metadata["start_char"] < chunks[i].metadata["end_char"]
        for i in range(len(chunks) - 1)
    )
    assert has_overlap
    for chunk in chunks:
        s, e = chunk.metadata["start_char"], chunk.metadata["end_char"]
        assert chunk.content == doc.content[s:e]


def test_chunker_protocol_conformance_and_iterable_input() -> None:
    chunker = RecursiveTextChunker(chunk_size=50, chunk_overlap=0)
    assert isinstance(chunker, Chunker)
    assert slimstack.Chunker is Chunker

    docs = (Document(id=f"d{i}", content=f"Doc {i} text.") for i in range(2))
    chunks = chunker.chunk(docs)
    assert [c.doc_id for c in chunks] == ["d0", "d1"]


@pytest.mark.parametrize("reserved_key", ["chunk_index", "start_char", "end_char"])
def test_reserved_metadata_keys_raise_value_error(reserved_key: str) -> None:
    doc = Document(content="Hello world.", metadata={reserved_key: 999})
    chunker = RecursiveTextChunker(chunk_size=50, chunk_overlap=0)
    with pytest.raises(ValueError, match="reserved chunker keys"):
        chunker.chunk(doc)


@pytest.mark.parametrize(
    ("content", "chunk_size", "chunk_overlap"),
    [
        ("A", 50, 10),
        ("Small document.", 100, 20),
        ("Para 1.\n\n\n\nPara 2.\n\n\nPara 3.", 15, 4),
        ("🚀✨ café naïve 日本語テスト データ処理", 12, 3),
        ("Wait... what?! No way!! Yes: indeed; maybe, perhaps.", 20, 5),
        ("indivisiblesegmentwithoutanyseparators", 11, 3),
        ("one two three four five", 14, 6),
        (("Word " * 4000).strip(), 800, 120),
    ],
)
def test_edge_cases_offsets_bounds_and_no_duplicates(
    content: str, chunk_size: int, chunk_overlap: int
) -> None:
    doc = Document(content=content, metadata={"source": "edge.txt"})
    chunker = RecursiveTextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = chunker.chunk(doc)

    assert len(chunks) >= 1
    seen_spans: set[tuple[int, int]] = set()
    for idx, chunk in enumerate(chunks):
        start = chunk.metadata["start_char"]
        end = chunk.metadata["end_char"]
        assert chunk.doc_id == doc.id
        assert chunk.metadata["source"] == "edge.txt"
        assert chunk.metadata["chunk_index"] == idx
        assert 0 <= start < end <= len(doc.content)
        assert chunk.content == doc.content[start:end]
        assert len(chunk.content) <= chunk_size
        assert (start, end) not in seen_spans
        seen_spans.add((start, end))


def test_multiple_identical_documents_isolated_and_ordered() -> None:
    doc_a = Document(content="Alpha beta.\n\nGamma delta.", metadata={"batch": "A"})
    doc_b = Document(content="Alpha beta.\n\nGamma delta.", metadata={"batch": "B"})
    chunker = RecursiveTextChunker(chunk_size=15, chunk_overlap=0)

    chunks = chunker.chunk([doc_a, doc_b])
    assert len(chunks) == 4
    assert [c.doc_id for c in chunks] == [doc_a.id, doc_a.id, doc_b.id, doc_b.id]
    assert [c.metadata["chunk_index"] for c in chunks] == [0, 1, 0, 1]
    assert [c.metadata["batch"] for c in chunks] == ["A", "A", "B", "B"]
