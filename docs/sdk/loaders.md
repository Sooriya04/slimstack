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

- **`load(source: str | Path) -> list[Document]`**
  Validates that `source` exists and is a regular file. Reads content and returns a single `Document(content=..., metadata={"source": str(path)})`.
  - Raises `FileNotFoundError` if the file does not exist or is not a regular file.
  - Raises `IsADirectoryError` if `source` is a directory.
