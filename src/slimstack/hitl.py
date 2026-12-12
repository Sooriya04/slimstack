"""Human-in-the-Loop (HITL) approval contracts and policy protocol for SlimStack."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from slimstack.types.messages import ToolCall

ApprovalDecision = Literal["approve", "reject", "edit"]


class PendingToolCall(BaseModel):
    """A tool call awaiting human or policy approval before execution."""

    model_config = ConfigDict(frozen=True)

    tool_call: ToolCall
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any]
    requires_approval: bool = True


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
