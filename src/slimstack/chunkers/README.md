# `slimstack.chunkers`

Document chunking primitives and splitters producing `Chunk` objects with exact character offsets.

```python
from slimstack import Chunker, MarkdownChunker, RecursiveTextChunker
# or
from slimstack.chunkers import Chunker, MarkdownChunker, RecursiveTextChunker
```

---

## `Chunker` (Protocol)

`@runtime_checkable` structural `Protocol`:

```python
def chunk(self, documents: Iterable[Document]) -> list[Chunk]: ...
```

---

## `RecursiveTextChunker`

```python
RecursiveTextChunker(
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    separators: Sequence[str] = ("\n\n", "\n", ". ", " "),
)
```

- **Methods:**
  - `split_text(text: str) -> list[str]` — splits raw strings by separator priority.
  - `chunk(documents: Document | Iterable[Document]) -> list[Chunk]` — splits one or more `Document`s independently.
- **Metadata added per chunk:** `chunk_index`, `start_char`, `end_char` (exact `[start_char, end_char)` offsets in `doc.content`).
- **Validation:**
  - `chunk_size <= 0` or `chunk_overlap < 0` or `chunk_overlap >= chunk_size` raises `ValueError`.
  - Raises `ValueError` if `doc.metadata` contains any reserved key (`chunk_index`, `start_char`, `end_char`).

---

## `MarkdownChunker`

```python
MarkdownChunker(
    chunk_size: int = 800,
    chunk_overlap: int = 120,
)
```

- Splits Markdown `Document`s along `h1`/`h2`/`h3` headings while protecting fenced code blocks (` ``` ` and `~~~`) from being treated as headings.
- **Metadata added per chunk:** `chunk_index`, `start_char`, `end_char`, plus heading breadcrumbs (`h1`, `h2`, `h3` when present).
- **Validation:** Rejects reserved metadata keys (`chunk_index`, `start_char`, `end_char`) with `ValueError`.

## Example

```python
from slimstack import Document, MarkdownChunker, RecursiveTextChunker

doc = Document(content="# Intro\n\nSlimStack is minimal.\n\n## Details\n\nNo bloat.")
chunks = MarkdownChunker(chunk_size=200, chunk_overlap=20).chunk(doc)
for c in chunks:
    print(c.metadata["chunk_index"], c.metadata.get("h1"), c.content)
```
