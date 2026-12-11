"""Lifecycle event contracts and minimal internal emission helper for SlimStack."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, Literal, Union

from pydantic import BaseModel, ConfigDict


class AgentStartEvent(BaseModel):
    """Emitted once when an Agent execution begins."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_agent_start"] = "on_agent_start"
    model: str
    max_iterations: int


class AgentEndEvent(BaseModel):
    """Emitted once when an Agent execution finishes."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_agent_end"] = "on_agent_end"
    iterations: int


class IterationEvent(BaseModel):
    """Emitted at the beginning of each Agent loop iteration."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_iteration"] = "on_iteration"
    iteration: int


class ModelStartEvent(BaseModel):
    """Emitted immediately before the Agent invokes the Model."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_model_start"] = "on_model_start"
    model: str
    iteration: int
    message_count: int
    stream: bool


class ModelEndEvent(BaseModel):
    """Emitted immediately after a Model invocation completes."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_model_end"] = "on_model_end"
    model: str
    iteration: int
    stream: bool


class ToolStartEvent(BaseModel):
    """Emitted immediately before an individual tool execution begins."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_tool_start"] = "on_tool_start"
    tool_name: str
    tool_call_id: str
    iteration: int
    arguments: dict[str, Any]


class ToolEndEvent(BaseModel):
    """Emitted after an individual tool execution succeeds."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_tool_end"] = "on_tool_end"
    tool_name: str
    tool_call_id: str
    iteration: int
    result: str


class ToolErrorEvent(BaseModel):
    """Emitted when an individual tool execution fails."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_tool_error"] = "on_tool_error"
    tool_name: str
    tool_call_id: str
    iteration: int
    error: str


LifecycleEvent = Union[
    AgentStartEvent,
    AgentEndEvent,
    IterationEvent,
    ModelStartEvent,
    ModelEndEvent,
    ToolStartEvent,
    ToolEndEvent,
    ToolErrorEvent,
]

_event_handler: ContextVar[Callable[[LifecycleEvent], None] | None] = ContextVar(
    "slimstack_lifecycle_event_handler",
    default=None,
)


def _emit_event(event: LifecycleEvent) -> None:
    """Emit a lifecycle event to the active internal handler, if any.

    Handler exceptions propagate directly without being swallowed.
    """
    handler = _event_handler.get()
    if handler is not None:
        handler(event)
