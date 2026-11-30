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

### `MarkdownLoader(encoding="utf-8-sig", errors="strict", max_bytes=None)`

Subclass of `TextLoader` that loads Markdown files verbatim into `Document` objects, preserving exact markdown syntax, frontmatter, code blocks, tables, and line endings (CRLF, LF, CR) using `newline=""` file reading.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `encoding` | `str` | `"utf-8-sig"` | Character encoding used to read the file. Automatically strips leading UTF-8 BOM (`\ufeff`). |
| `errors` | `str` | `"strict"` | Encoding error handling scheme (e.g. `"strict"`, `"replace"`, `"ignore"`). |
| `max_bytes` | `int \| None` | `None` | Optional file size ceiling in bytes. If `size_bytes > max_bytes`, raises `ValueError`. |

#### Example Usage

```python
from slimstack.loaders import MarkdownLoader

loader = MarkdownLoader()
docs = loader.load("docs/architecture.md")

print(f"Loaded: {docs[0].metadata['file_name']}")
print("Raw Markdown:\n", docs[0].content)
```

---

### `PDFLoader(password=None, max_bytes=None)`

Loader for PDF documents using `pypdf`. Handles path validation, pre-read file size guards, corrupted file rejection, and password-protected PDF decryption.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `password` | `str \| None` | `None` | Optional password for decrypting password-protected PDFs. |
| `max_bytes` | `int \| None` | `None` | Optional file size ceiling in bytes. If `size_bytes > max_bytes`, raises `ValueError`. |

#### Example Usage

```python
from slimstack.loaders import PDFLoader

# Basic loading
loader = PDFLoader()
docs = loader.load("docs/paper.pdf")
print(f"Loaded {docs[0].metadata['file_name']}, total pages: {docs[0].metadata['total_pages']}")

# Password-protected loading
secure_loader = PDFLoader(password="mysecret")
secure_docs = secure_loader.load("docs/confidential.pdf")
```
