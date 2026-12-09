"""
slimstack: The unbloated AI stack.
Minimal, zero-dependency inference and agent primitives.
"""

from slimstack.agents import Agent, AgentResult, run_agent
from slimstack.chunkers import Chunker, MarkdownChunker, RecursiveTextChunker
from slimstack.embeddings import Embedder, EmbeddingError, OpenAIEmbeddings
from slimstack.loaders import MarkdownLoader, PDFLoader, TextLoader
from slimstack.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryBufferMemory,
    ConversationSummaryMemory,
    ConversationTokenBufferMemory,
    Entity,
    EntityMemory,
    KnowledgeGraphMemory,
    LongTermMemory,
    MemoryEntry,
    Relation,
)
from slimstack.models import Model, ModelError
from slimstack.retrieval import Retrieval, RetrievedChunk
from slimstack.tools import Tool, ToolError, ToolRegistry, ToolResult, tool
from slimstack.types import Chunk, Document
from slimstack.vectorstores import (
    InMemoryVectorStore,
    SearchResult,
    VectorRecord,
    VectorStore,
    VectorStoreError,
)

__version__ = "0.0.1"
__author__ = "Sooriya"

__all__ = [
    "Agent",
    "AgentResult",
    "Chunk",
    "Chunker",
    "ConversationBufferMemory",
    "ConversationBufferWindowMemory",
    "ConversationSummaryBufferMemory",
    "ConversationSummaryMemory",
    "ConversationTokenBufferMemory",
    "Document",
    "Embedder",
    "EmbeddingError",
    "Entity",
    "EntityMemory",
    "InMemoryVectorStore",
    "KnowledgeGraphMemory",
    "LongTermMemory",
    "MarkdownChunker",
    "MarkdownLoader",
    "MemoryEntry",
    "Model",
    "ModelError",
    "OpenAIEmbeddings",
    "PDFLoader",
    "RecursiveTextChunker",
    "Relation",
    "Retrieval",
    "RetrievedChunk",
    "SearchResult",
    "TextLoader",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "VectorRecord",
    "VectorStore",
    "VectorStoreError",
    "run_agent",
    "tool",
    "__version__",
]
