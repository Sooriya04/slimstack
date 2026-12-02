"""Document chunking utilities for SlimStack."""

from slimstack.chunkers.base import Chunker
from slimstack.chunkers.recursive import RecursiveTextChunker

__all__ = ["Chunker", "RecursiveTextChunker"]
