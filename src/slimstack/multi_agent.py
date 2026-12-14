"""Minimal agent composition primitives for SlimStack."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from slimstack.tools.decorators import Tool, tool

if TYPE_CHECKING:
    from slimstack.agents import AgentResult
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


def agent_as_tool(
    agent: RunnableAgent,
    name: str,
    description: str,
    *,
    requires_approval: bool = False,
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
        result = await agent.run(task)
        if result.termination_reason == "awaiting_approval":
            raise RuntimeError(
                f"Delegated agent '{name}' paused awaiting approval; cannot complete tool call."
            )
        if result.parsed_output is not None:
            return result.parsed_output
        return result.content or ""

    return _invoke_agent
