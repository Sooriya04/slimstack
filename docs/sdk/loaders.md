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
# Metadata: {'source': 'data/notes.txt'}
```

---

## 2. API Reference

### `TextLoader(encoding="utf-8", errors="strict")`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `encoding` | `str` | `"utf-8"` | Character encoding used to read the file. |
| `errors` | `str` | `"strict"` | Encoding error handling scheme (e.g. `"strict"`, `"replace"`, `"ignore"`). |

#### Methods

- **`lazy_load(source: str | Path) -> Iterator[Document]`**
  Lazily reads and yields `Document(content=..., metadata={"source": str(path)})`.
  - Raises `FileNotFoundError` if the path does not exist (includes `str(path)`).
  - Raises `IsADirectoryError` if `source` is a directory (includes `str(path)`).
  - Raises `ValueError` if `source` is not a regular file (includes `str(path)`).
  - Raises `ValueError` (chained from `UnicodeDecodeError`) if decoding fails, including filename and encoding in the message.

- **`load(source: str | Path) -> list[Document]`**
  Calls `list(self.lazy_load(source))` to return all documents in memory.
