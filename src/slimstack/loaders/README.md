# `slimstack.loaders`

Minimal, zero-bloat document loaders with `lazy_load()` streaming and `load()` wrappers.

## Public API
- `TextLoader`: Plain-text loader with `utf-8-sig` BOM stripping, `max_bytes` size guard, strict path validation, and `source`/`file_name`/`size_bytes` metadata.
- `MarkdownLoader`: Verbatim Markdown loader preserving newlines (`newline=""`), optional frontmatter extraction, and code-fence-aware header splitting.
- `PDFLoader`: Page-by-page PDF loader (`pypdf`) with `max_bytes` guard, password decryption, and `page` / `page_number` metadata.

## Example
```python
from slimstack import TextLoader

docs = TextLoader(max_bytes=10_000_000).load("notes.txt")
```
