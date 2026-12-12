"""Provider-independent engine I/O contracts for SlimStack."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from slimstack.types.messages import Message

if TYPE_CHECKING:
    from slimstack.hitl import ApprovalRequest, PendingExecution


class Usage(BaseModel):
    """Token consumption metrics for a model interaction."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class ModelResponse(BaseModel):
    """Complete output produced by a language model."""

    model_config = ConfigDict(frozen=True)

    message: Message
    usage: Usage | None = None


class ToolCallDelta(BaseModel):
    """An incremental tool-call fragment emitted during streaming."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    id: str | None = None
    name: str | None = None
    arguments_delta: str | None = None


class StreamChunk(BaseModel):
    """A streaming token or metadata delta produced during model generation."""

    model_config = ConfigDict(frozen=True)

    delta: str
    tool_calls: tuple[ToolCallDelta, ...] | None = None
    finish_reason: str | None = None
    usage: Usage | None = None
    approval_request: ApprovalRequest | None = None
    pending_state: PendingExecution | None = None
