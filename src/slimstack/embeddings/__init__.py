"""Provider-independent embedding contracts for SlimStack."""

from slimstack.embeddings.base import Embedder, EmbeddingError
from slimstack.embeddings.openai import OpenAIEmbeddings

__all__ = ["Embedder", "EmbeddingError", "OpenAIEmbeddings"]
