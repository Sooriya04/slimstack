"""Lifecycle event contracts and minimal internal emission helper for SlimStack."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import Any, Literal, Protocol, Union, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from slimstack.types.engine import Usage

ExecutionStatus = Literal["completed", "failed", "cancelled"]


class AgentStartEvent(BaseModel):
    """Emitted once when an Agent execution begins."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_agent_start"] = "on_agent_start"
    run_id: str = ""
    model: str
    max_iterations: int


class AgentEndEvent(BaseModel):
    """Emitted once when an Agent execution finishes."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_agent_end"] = "on_agent_end"
    run_id: str = ""
    iterations: int
    status: ExecutionStatus = "completed"


class IterationEvent(BaseModel):
    """Emitted at the beginning of each Agent loop iteration."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_iteration"] = "on_iteration"
    run_id: str = ""
    iteration: int


class ModelStartEvent(BaseModel):
    """Emitted immediately before the Agent invokes the Model."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_model_start"] = "on_model_start"
    run_id: str = ""
    model: str
    iteration: int
    message_count: int
    stream: bool


class ModelEndEvent(BaseModel):
    """Emitted immediately after a Model invocation completes."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_model_end"] = "on_model_end"
    run_id: str = ""
    model: str
    iteration: int
    stream: bool
    usage: Usage | None = None


class ToolStartEvent(BaseModel):
    """Emitted immediately before an individual tool execution begins."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_tool_start"] = "on_tool_start"
    run_id: str = ""
    tool_name: str
    tool_call_id: str
    iteration: int
    arguments: dict[str, Any]


class ToolEndEvent(BaseModel):
    """Emitted after an individual tool execution succeeds."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_tool_end"] = "on_tool_end"
    run_id: str = ""
    tool_name: str
    tool_call_id: str
    iteration: int
    result: str
    duration_ms: float = Field(default=0.0, ge=0.0)


class ToolErrorEvent(BaseModel):
    """Emitted when an individual tool execution fails."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_tool_error"] = "on_tool_error"
    run_id: str = ""
    tool_name: str
    tool_call_id: str
    iteration: int
    error: str
    duration_ms: float = Field(default=0.0, ge=0.0)


class OutputCorrectionEvent(BaseModel):
    """Emitted after each bounded structured-output correction attempt."""

    model_config = ConfigDict(frozen=True)

    event: Literal["on_output_correction"] = "on_output_correction"
    run_id: str = ""
    iteration: int
    attempt: int
    error: str
    succeeded: bool


LifecycleEvent = Union[
    AgentStartEvent,
    AgentEndEvent,
    IterationEvent,
    ModelStartEvent,
    ModelEndEvent,
    ToolStartEvent,
    ToolEndEvent,
    ToolErrorEvent,
    OutputCorrectionEvent,
]

_logger = logging.getLogger("slimstack.events")


@runtime_checkable
class CallbackHandler(Protocol):
    """Minimal callback protocol for observing SlimStack lifecycle events."""

    def on_event(self, event: LifecycleEvent) -> Any:
        """Handle a lifecycle event synchronously or asynchronously."""


CallbackLike = Union[CallbackHandler, Callable[[LifecycleEvent], Any]]

_event_handler: ContextVar[Callable[[LifecycleEvent], None] | None] = ContextVar(
    "slimstack_lifecycle_event_handler",
    default=None,
)
_callback_handlers: ContextVar[tuple[Callable[[LifecycleEvent], Any], ...]] = ContextVar(
    "slimstack_callback_handlers",
    default=(),
)


def _resolve_callbacks(
    callbacks: Sequence[CallbackLike] | None,
) -> tuple[Callable[[LifecycleEvent], Any], ...]:
    """Validate and normalize callback handlers into a tuple of callables."""
    if not callbacks:
        return ()
    resolved: list[Callable[[LifecycleEvent], Any]] = []
    for item in callbacks:
        on_event = getattr(item, "on_event", None)
        if callable(on_event):
            resolved.append(on_event)
        elif callable(item):
            resolved.append(item)
        else:
            raise TypeError(
                f"Callback must implement on_event(event) or be callable, got {type(item).__name__}."
            )
    return tuple(resolved)


def _emit_event(event: LifecycleEvent) -> None:
    """Emit a lifecycle event to the active internal handler, if any.

    Handler exceptions propagate directly without being swallowed.
    """
    handler = _event_handler.get()
    if handler is not None:
        handler(event)


async def _aemit_event(event: LifecycleEvent) -> None:
    """Emit a lifecycle event to the internal hook and all scoped callbacks.

    Callback exceptions are isolated per handler and logged via ``slimstack.events``,
    while ``asyncio.CancelledError`` and ``GeneratorExit`` propagate immediately.
    """
    _emit_event(event)
    for cb in _callback_handlers.get():
        try:
            result = cb(event)
            if inspect.isawaitable(result):
                await result
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except Exception:
            _logger.exception(
                "Callback handler %r failed while handling %s",
                cb,
                event.event,
            )
