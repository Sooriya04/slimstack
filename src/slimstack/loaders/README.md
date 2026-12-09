# `slimstack.loaders`

Minimal, zero-bloat document loaders with `lazy_load()` streaming and `load()` convenience wrappers.

```python
from slimstack import MarkdownLoader, PDFLoader, TextLoader
# or
from slimstack.loaders import MarkdownLoader, PDFLoader, TextLoader
```

---

## `TextLoader`

```python
TextLoader(
    encoding: str = "utf-8-sig",
    errors: str = "strict",
    max_bytes: int | None = None,
)
```

- **Methods:**
  - `lazy_load(source: str | Path) -> Iterator[Document]`
  - `load(source: str | Path) -> list[Document]`
- **Behavior:** Strips UTF-8 BOM (`\ufeff`) by default (`utf-8-sig`), populates `metadata` with `source`, `file_name`, and `size_bytes`.
- **Validation & Errors:**
  - Rejects negative `max_bytes` in `__init__` (`ValueError`).
  - Raises `FileNotFoundError` (missing path), `IsADirectoryError` (directory), `ValueError` (non-regular file, `size_bytes > max_bytes`, or decode failure).

---

## `MarkdownLoader`

Subclass of `TextLoader` (`_newline = ""`) that loads `.md` files **verbatim**—preserving exact line endings (`\r\n`, `\n`, `\r`), frontmatter, code blocks, and tables without mutating content. Use `MarkdownChunker` to split by headings.

---

## `PDFLoader`

```python
PDFLoader(
    password: str | None = None,
    max_bytes: int | None = None,
)
```

- Uses `pypdf` to yield one `Document` per page with `page` (0-indexed) and `page_number` (1-indexed) in `metadata`, plus `source`, `file_name`, `size_bytes`.
- Safely closes underlying file handles in `finally` blocks (including on early generator termination).
- Raises `ValueError` on corrupted/empty PDFs, missing password on encrypted PDFs, or failed decryption.

## Example

```python
from slimstack import MarkdownLoader, PDFLoader, TextLoader

txt_docs = TextLoader(max_bytes=10_000_000).load("notes.txt")
md_docs = MarkdownLoader().load("README.md")
for page in PDFLoader().lazy_load("report.pdf"):
    print(page.metadata["page_number"], len(page.content))
```
