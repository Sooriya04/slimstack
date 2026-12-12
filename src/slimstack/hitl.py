"""Human-in-the-Loop (HITL) approval contracts and policy protocol for SlimStack."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from slimstack.types.messages import Message, ToolCall

ApprovalDecision = Literal["approve", "reject", "edit", "cancel"]


class PendingToolCall(BaseModel):
    """A tool call awaiting human or policy approval before execution."""

    model_config = ConfigDict(frozen=True)

    tool_call: ToolCall
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any]
    requires_approval: bool = True

    @model_validator(mode="after")
    def _validate_tool_identity(self) -> PendingToolCall:
        if self.tool_name != self.tool_call.name:
            raise ValueError(
                f"PendingToolCall.tool_name ({self.tool_name!r}) must match "
                f"tool_call.name ({self.tool_call.name!r})."
            )
        return self


class ApprovalRequest(BaseModel):
    """Batch of pending tool calls presented to an ApprovalPolicy."""

    model_config = ConfigDict(frozen=True)

    run_id: str = Field(min_length=1)
    iteration: int = Field(ge=1)
    pending_calls: tuple[PendingToolCall, ...] = Field(min_length=1)


class ApprovalResponse(BaseModel):
    """Decision for a single pending tool call."""

    model_config = ConfigDict(frozen=True)

    tool_call_id: str = Field(min_length=1)
    decision: ApprovalDecision
    modified_arguments: dict[str, Any] | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def _validate_edit_arguments(self) -> ApprovalResponse:
        if self.decision == "edit" and self.modified_arguments is None:
            raise ValueError("modified_arguments must be provided when decision is 'edit'.")
        return self


class PendingExecution(BaseModel):
    """In-memory snapshot of a paused Agent execution awaiting approval decisions."""

    model_config = ConfigDict(frozen=True)

    pause_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    run_id: str = Field(min_length=1)
    iteration: int = Field(ge=1)
    messages: tuple[Message, ...]
    turn_messages: tuple[Message, ...]
    fallback_base: tuple[Message, ...] = ()
    fallback_added: tuple[Message, ...] = ()
    tool_executions: int = Field(default=0, ge=0)
    approval_request: ApprovalRequest
    resolved_results: dict[str, Message] = Field(default_factory=dict)
    model_kwargs: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class ApprovalPolicy(Protocol):
    """Protocol for evaluating tool-call approval requests.

    Returning ``None`` indicates the approval request is unresolved (execution
    must pause rather than treating ``None`` as automatic approval).
    """

    async def evaluate(
        self, request: ApprovalRequest
    ) -> Sequence[ApprovalResponse] | None:
        """Evaluate pending tool calls and return decisions, or None if unresolved."""
        ...


from slimstack.types.engine import StreamChunk  # noqa: E402

StreamChunk.model_rebuild()
