"""Minimal agent composition and delegation contracts for SlimStack."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from slimstack.tools.decorators import Tool, tool

if TYPE_CHECKING:
    from slimstack.agents import AgentResult, TerminationReason
    from slimstack.events import CallbackLike
    from slimstack.types.messages import Message


@runtime_checkable
class RunnableAgent(Protocol):
    """Minimal async execution contract satisfied by Agent and compatible runners."""

    async def run(
        self,
        input_or_messages: str | Sequence[Message],
        *,
        callbacks: Sequence[CallbackLike] | None = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Execute the agent on an input string or message history."""
        ...


class DelegationResult(BaseModel):
    """Structured outcome of a delegated child agent execution."""

    model_config = ConfigDict(frozen=True)

    agent_name: str
    run_id: str | None = None
    content: str | None = None
    parsed_output: Any = None
    iterations: int = Field(ge=0)
    tool_executions: int = Field(default=0, ge=0)
    termination_reason: str = "completed"


class DelegationError(RuntimeError):
    """Raised when a delegated child agent fails to complete execution."""

    def __init__(
        self,
        agent_name: str,
        message: str,
        *,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(f"Delegated agent '{agent_name}' failed: {message}")
        self.agent_name = agent_name
        self.cause = cause


def agent_as_tool(
    agent: RunnableAgent,
    name: str,
    description: str,
    *,
    requires_approval: bool = False,
    return_result: bool = False,
) -> Tool:
    """Wrap a RunnableAgent as a standard SlimStack Tool."""
    if not isinstance(agent, RunnableAgent):
        raise TypeError(
            f"Expected RunnableAgent, got {type(agent).__name__}."
        )
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Tool name must be a non-empty string.")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Tool description must be a non-empty string.")

    @tool(name=name, description=description, requires_approval=requires_approval)
    async def _invoke_agent(task: str) -> Any:
        try:
            result = await agent.run(task)
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except DelegationError:
            raise
        except Exception as exc:
            raise DelegationError(name, str(exc), cause=exc) from exc

        if result.termination_reason == "awaiting_approval":
            raise DelegationError(
                name,
                "paused awaiting approval; cannot complete tool call.",
            )
        if return_result:
            return DelegationResult(
                agent_name=name,
                run_id=getattr(result, "run_id", None),
                content=result.content,
                parsed_output=result.parsed_output,
                iterations=result.iterations,
                tool_executions=result.tool_executions,
                termination_reason=result.termination_reason,
            )
        if result.parsed_output is not None:
            return result.parsed_output
        return result.content or ""

    return _invoke_agent
