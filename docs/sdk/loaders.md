# Document Loaders (`slimstack.loaders`)

The `slimstack.loaders` package provides minimal, zero-bloat loaders for ingesting files into `Document` objects.

---

## 1. Quickstart & Command-Line Usage

```python
from pathlib import Path
from slimstack.loaders import TextLoader

loader = TextLoader(encoding="utf-8")
docs = loader.load("data/notes.txt")

print(f"Loaded {len(docs)} document:")
print("Content:", docs[0].content)
print("Metadata:", docs[0].metadata)
# Output:
# Loaded 1 document:
# Content: ...
# Metadata: {'source': 'data/notes.txt', 'file_name': 'notes.txt', 'size_bytes': 142}
```

---

## 2. API Reference

### `TextLoader(encoding="utf-8-sig", errors="strict", max_bytes=None)`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `encoding` | `str` | `"utf-8-sig"` | Character encoding used to read the file. Automatically strips leading UTF-8 BOM (`\ufeff`). |
| `errors` | `str` | `"strict"` | Encoding error handling scheme (e.g. `"strict"`, `"replace"`, `"ignore"`). |
| `max_bytes` | `int \| None` | `None` | Optional file size ceiling in bytes. If `size_bytes > max_bytes`, raises `ValueError`. |

#### Methods

- **`lazy_load(source: str | Path) -> Iterator[Document]`**
  Lazily reads and yields `Document(content=..., metadata={"source": str(path), "file_name": path.name, "size_bytes": size_bytes})`.
  - Raises `FileNotFoundError` if the path does not exist (includes `str(path)`).
  - Raises `IsADirectoryError` if `source` is a directory (includes `str(path)`).
  - Raises `ValueError` if `source` is not a regular file (includes `str(path)`).
  - Raises `ValueError` if file size exceeds `max_bytes` (includes `str(path)`, `size_bytes`, `max_bytes`).
  - Raises `ValueError` (chained from `UnicodeDecodeError`) if decoding fails, including filename and encoding in the message.

- **`load(source: str | Path) -> list[Document]`**
  Calls `list(self.lazy_load(source))` to return all documents in memory.

---

### `MarkdownLoader(encoding="utf-8-sig", errors="strict", max_bytes=None, *, split_by_headers=False, extract_frontmatter=True)`

Subclass of `TextLoader` that adds YAML frontmatter extraction and optional header-aware section splitting.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `encoding` | `str` | `"utf-8-sig"` | Character encoding used to read the file. Automatically strips leading UTF-8 BOM (`\ufeff`). |
| `errors` | `str` | `"strict"` | Encoding error handling scheme (e.g. `"strict"`, `"replace"`, `"ignore"`). |
| `max_bytes` | `int \| None` | `None` | Optional file size ceiling in bytes. |
| `split_by_headers` | `bool` | `False` | When True, splits the markdown file into sections based on `#` headings and populates `header` and `header_level` in metadata. Preserves `#` comments inside code fences. |
| `extract_frontmatter` | `bool` | `True` | When True, parses YAML frontmatter at line 0 into `doc.metadata` and strips it from `doc.content`. |

#### Example Usage

```python
from slimstack.loaders import MarkdownLoader

loader = MarkdownLoader(split_by_headers=True, extract_frontmatter=True)
docs = loader.load("docs/guide.md")

for doc in docs:
    header = doc.metadata.get("header", "Preamble")
    print(f"[{header}] {doc.content[:50]}...")
```
