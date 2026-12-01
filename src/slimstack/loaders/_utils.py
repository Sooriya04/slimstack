"""Shared file validation helpers for SlimStack document loaders."""

from __future__ import annotations

from pathlib import Path


def validate_max_bytes(max_bytes: int | None) -> None:
    """Ensure max_bytes is non-negative when specified."""
    if max_bytes is not None and max_bytes < 0:
        raise ValueError(f"max_bytes cannot be negative, got {max_bytes}")


def validate_file(source: str | Path, max_bytes: int | None = None) -> tuple[Path, int]:
    """Validate path existence, regular-file status, and size limits."""
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Expected a regular file, but found a directory: {path}")
    if not path.is_file():
        raise ValueError(f"Source is not a regular file: {path}")

    size_bytes = path.stat().st_size
    if max_bytes is not None and size_bytes > max_bytes:
        raise ValueError(
            f"File '{path}' exceeds max_bytes limit of {max_bytes} bytes "
            f"(file size: {size_bytes} bytes)"
        )
    return path, size_bytes
