# `slimstack.chunkers`

Document chunking primitives and splitters.

## Public API
- `Chunker`: `@runtime_checkable` `Protocol` defining `chunk(documents: Iterable[Document]) -> list[Chunk]`.
- `RecursiveTextChunker`: Splits `Document`s recursively by separator hierarchy with configurable `chunk_size`, `chunk_overlap`, and exact `[start_char, end_char)` offsets.
- `MarkdownChunker`: Splits Markdown documents while preserving `h1`/`h2`/`h3` header breadcrumbs and protecting fenced code blocks (` ``` ` and `~~~`).

## Example
```python
from slimstack import Document, RecursiveTextChunker

chunker = RecursiveTextChunker(chunk_size=500, chunk_overlap=50)
chunks = chunker.chunk([Document(content="...")])
```
