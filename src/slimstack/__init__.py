"""
slimstack: The unbloated AI stack.
Minimal, zero-dependency inference and agent primitives.
"""

from slimstack.agents import (
    Agent,
    AgentResult,
    AgentTerminationError,
    AgentTimeoutError,
    MaxIterationsError,
    MaxToolExecutionsError,
    TerminationReason,
    run_agent,
)
from slimstack.context import MemoryOperationError
from slimstack.events import (
    AgentEndEvent,
    AgentStartEvent,
    CallbackHandler,
    ExecutionStatus,
    IterationEvent,
    LifecycleEvent,
    ModelEndEvent,
    ModelStartEvent,
    ToolEndEvent,
    ToolErrorEvent,
    ToolStartEvent,
)
from slimstack.chunkers import Chunker, MarkdownChunker, RecursiveTextChunker
from slimstack.context import reduce_context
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
from slimstack.models import Model, ModelError, ModelTimeoutError, RetryPolicy
from slimstack.parsers import (
    JsonParser,
    OutputParseError,
    OutputParser,
    OutputParserError,
    OutputValidationError,
    StrParser,
)
from slimstack.retrieval import Retrieval, RetrievedChunk
from slimstack.tokens import (
    ContextBudgetExceededError,
    TokenCounter,
    estimate_context_tokens,
    estimate_message_tokens,
    estimate_tool_schemas_tokens,
)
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
    "AgentEndEvent",
    "AgentResult",
    "AgentStartEvent",
    "AgentTerminationError",
    "AgentTimeoutError",
    "CallbackHandler",
    "Chunk",
    "Chunker",
    "ContextBudgetExceededError",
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
    "ExecutionStatus",
    "InMemoryVectorStore",
    "IterationEvent",
    "JsonParser",
    "KnowledgeGraphMemory",
    "LifecycleEvent",
    "LongTermMemory",
    "MarkdownChunker",
    "MarkdownLoader",
    "MaxIterationsError",
    "MaxToolExecutionsError",
    "MemoryEntry",
    "MemoryOperationError",
    "Model",
    "ModelEndEvent",
    "ModelError",
    "ModelStartEvent",
    "ModelTimeoutError",
    "OpenAIEmbeddings",
    "OutputParseError",
    "OutputParser",
    "OutputParserError",
    "OutputValidationError",
    "PDFLoader",
    "RecursiveTextChunker",
    "Relation",
    "Retrieval",
    "RetrievedChunk",
    "RetryPolicy",
    "SearchResult",
    "StrParser",
    "TerminationReason",
    "TextLoader",
    "TokenCounter",
    "Tool",
    "ToolEndEvent",
    "ToolError",
    "ToolErrorEvent",
    "ToolRegistry",
    "ToolResult",
    "ToolStartEvent",
    "VectorRecord",
    "VectorStore",
    "VectorStoreError",
    "estimate_context_tokens",
    "estimate_message_tokens",
    "estimate_tool_schemas_tokens",
    "reduce_context",
    "run_agent",
    "tool",
    "__version__",
]
