"""
slimstack: The unbloated AI stack.
Minimal, async-first inference and agent primitives.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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
    from slimstack.checkpoints import (
        CHECKPOINT_VERSION,
        AgentState,
        CheckpointError,
        CheckpointStatus,
        CheckpointStore,
        CheckpointSummary,
        CleanupResult,
        InMemoryCheckpointStore,
        InterruptedRunState,
        JSONLCheckpointStore,
        RetentionPolicy,
        RunRecoveryInfo,
        SQLiteCheckpointStore,
        assess_run_recovery,
    )
    from slimstack.chunkers import Chunker, MarkdownChunker, RecursiveTextChunker
    from slimstack.context import MemoryOperationError, reduce_context
    from slimstack.embeddings import Embedder, EmbeddingError, OpenAIEmbeddings
    from slimstack.events import (
        AgentEndEvent,
        AgentStartEvent,
        CallbackHandler,
        CallbackLike,
        ExecutionStatus,
        IterationEvent,
        LifecycleEvent,
        ModelEndEvent,
        ModelStartEvent,
        OutputCorrectionEvent,
        ToolEndEvent,
        ToolErrorEvent,
        ToolStartEvent,
    )
    from slimstack.hitl import (
        ApprovalDecision,
        ApprovalPolicy,
        ApprovalRequest,
        ApprovalResponse,
        PendingExecution,
        PendingToolCall,
    )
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
    from slimstack.multi_agent import (
        DelegationError,
        DelegationPolicy,
        DelegationResult,
        RunnableAgent,
        run_parallel_agents,
        run_sequential_agents,
    )
    from slimstack.parsers import (
        BooleanParser,
        CsvParser,
        EnumParser,
        JsonParser,
        ListParser,
        MarkdownParser,
        NumberParser,
        OutputConfig,
        OutputMode,
        OutputParseError,
        OutputParser,
        OutputParserError,
        OutputValidationError,
        PydanticParser,
        StrParser,
        XmlParser,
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
    from slimstack.types import (
        Chunk,
        Document,
        Message,
        ModelResponse,
        Role,
        StreamChunk,
        ToolCall,
        ToolCallDelta,
        Usage,
    )
    from slimstack.vectorstores import (
        InMemoryVectorStore,
        SearchResult,
        VectorRecord,
        VectorStore,
        VectorStoreError,
    )

__version__ = "0.1.0"
__author__ = "Sooriya"

_EXPORTS: dict[str, str] = {
    "Agent": "slimstack.agents",
    "AgentResult": "slimstack.agents",
    "AgentTerminationError": "slimstack.agents",
    "AgentTimeoutError": "slimstack.agents",
    "MaxIterationsError": "slimstack.agents",
    "MaxToolExecutionsError": "slimstack.agents",
    "TerminationReason": "slimstack.agents",
    "run_agent": "slimstack.agents",
    "MemoryOperationError": "slimstack.context",
    "reduce_context": "slimstack.context",
    "AgentEndEvent": "slimstack.events",
    "AgentStartEvent": "slimstack.events",
    "CallbackHandler": "slimstack.events",
    "CallbackLike": "slimstack.events",
    "ExecutionStatus": "slimstack.events",
    "IterationEvent": "slimstack.events",
    "LifecycleEvent": "slimstack.events",
    "ModelEndEvent": "slimstack.events",
    "ModelStartEvent": "slimstack.events",
    "OutputCorrectionEvent": "slimstack.events",
    "ToolEndEvent": "slimstack.events",
    "ToolErrorEvent": "slimstack.events",
    "ToolStartEvent": "slimstack.events",
    "CHECKPOINT_VERSION": "slimstack.checkpoints",
    "AgentState": "slimstack.checkpoints",
    "CheckpointError": "slimstack.checkpoints",
    "CheckpointStatus": "slimstack.checkpoints",
    "CheckpointStore": "slimstack.checkpoints",
    "CheckpointSummary": "slimstack.checkpoints",
    "CleanupResult": "slimstack.checkpoints",
    "InMemoryCheckpointStore": "slimstack.checkpoints",
    "InterruptedRunState": "slimstack.checkpoints",
    "JSONLCheckpointStore": "slimstack.checkpoints",
    "RetentionPolicy": "slimstack.checkpoints",
    "RunRecoveryInfo": "slimstack.checkpoints",
    "SQLiteCheckpointStore": "slimstack.checkpoints",
    "assess_run_recovery": "slimstack.checkpoints",
    "Chunker": "slimstack.chunkers",
    "MarkdownChunker": "slimstack.chunkers",
    "RecursiveTextChunker": "slimstack.chunkers",
    "Embedder": "slimstack.embeddings",
    "EmbeddingError": "slimstack.embeddings",
    "OpenAIEmbeddings": "slimstack.embeddings",
    "ApprovalDecision": "slimstack.hitl",
    "ApprovalPolicy": "slimstack.hitl",
    "ApprovalRequest": "slimstack.hitl",
    "ApprovalResponse": "slimstack.hitl",
    "PendingExecution": "slimstack.hitl",
    "PendingToolCall": "slimstack.hitl",
    "MarkdownLoader": "slimstack.loaders",
    "PDFLoader": "slimstack.loaders",
    "TextLoader": "slimstack.loaders",
    "ConversationBufferMemory": "slimstack.memory",
    "ConversationBufferWindowMemory": "slimstack.memory",
    "ConversationSummaryBufferMemory": "slimstack.memory",
    "ConversationSummaryMemory": "slimstack.memory",
    "ConversationTokenBufferMemory": "slimstack.memory",
    "Entity": "slimstack.memory",
    "EntityMemory": "slimstack.memory",
    "KnowledgeGraphMemory": "slimstack.memory",
    "LongTermMemory": "slimstack.memory",
    "MemoryEntry": "slimstack.memory",
    "Relation": "slimstack.memory",
    "Model": "slimstack.models",
    "ModelError": "slimstack.models",
    "ModelTimeoutError": "slimstack.models",
    "RetryPolicy": "slimstack.models",
    "DelegationError": "slimstack.multi_agent",
    "DelegationPolicy": "slimstack.multi_agent",
    "DelegationResult": "slimstack.multi_agent",
    "RunnableAgent": "slimstack.multi_agent",
    "run_parallel_agents": "slimstack.multi_agent",
    "run_sequential_agents": "slimstack.multi_agent",
    "BooleanParser": "slimstack.parsers",
    "CsvParser": "slimstack.parsers",
    "EnumParser": "slimstack.parsers",
    "JsonParser": "slimstack.parsers",
    "ListParser": "slimstack.parsers",
    "MarkdownParser": "slimstack.parsers",
    "NumberParser": "slimstack.parsers",
    "OutputConfig": "slimstack.parsers",
    "OutputMode": "slimstack.parsers",
    "OutputParseError": "slimstack.parsers",
    "OutputParser": "slimstack.parsers",
    "OutputParserError": "slimstack.parsers",
    "OutputValidationError": "slimstack.parsers",
    "PydanticParser": "slimstack.parsers",
    "StrParser": "slimstack.parsers",
    "XmlParser": "slimstack.parsers",
    "Retrieval": "slimstack.retrieval",
    "RetrievedChunk": "slimstack.retrieval",
    "ContextBudgetExceededError": "slimstack.tokens",
    "TokenCounter": "slimstack.tokens",
    "estimate_context_tokens": "slimstack.tokens",
    "estimate_message_tokens": "slimstack.tokens",
    "estimate_tool_schemas_tokens": "slimstack.tokens",
    "Tool": "slimstack.tools",
    "ToolError": "slimstack.tools",
    "ToolRegistry": "slimstack.tools",
    "ToolResult": "slimstack.tools",
    "tool": "slimstack.tools",
    "Chunk": "slimstack.types",
    "Document": "slimstack.types",
    "Message": "slimstack.types",
    "ModelResponse": "slimstack.types",
    "Role": "slimstack.types",
    "StreamChunk": "slimstack.types",
    "ToolCall": "slimstack.types",
    "ToolCallDelta": "slimstack.types",
    "Usage": "slimstack.types",
    "InMemoryVectorStore": "slimstack.vectorstores",
    "SearchResult": "slimstack.vectorstores",
    "VectorRecord": "slimstack.vectorstores",
    "VectorStore": "slimstack.vectorstores",
    "VectorStoreError": "slimstack.vectorstores",
}

__all__ = [*sorted(_EXPORTS), "__version__"]


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
