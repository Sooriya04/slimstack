"""Minimal agent composition and delegation contracts for SlimStack."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from slimstack.tools.decorators import Tool, tool
from slimstack.types.messages import Message

if TYPE_CHECKING:
    from slimstack.agents import AgentResult
    from slimstack.events import CallbackLike

ContextInput = Sequence[Message] | Mapping[str, Any] | str


def _normalize_context(context: ContextInput | None) -> tuple[Message, ...]:
    """Convert explicit context into an immutable tuple of Messages without mutating caller data."""
    if context is None:
        return ()
    if isinstance(context, str):
        return (Message(role="system", content=context),) if context else ()
    if isinstance(context, Mapping):
        if not context:
            return ()
        serialized = json.dumps(dict(context), sort_keys=True, default=str)
        return (Message(role="system", content=f"Shared context:\n{serialized}"),)
    if isinstance(context, Sequence):
        msgs: list[Message] = []
        for item in context:
            if not isinstance(item, Message):
                raise TypeError(
                    f"Sequence context items must be Message instances, got {type(item).__name__}."
                )
            msgs.append(item)
        return tuple(msgs)
    raise TypeError(
        f"context must be str, Mapping, Sequence[Message], or None; got {type(context).__name__}."
    )


def _merge_input_with_context(
    task_input: str | Sequence[Message],
    context_msgs: tuple[Message, ...],
) -> str | list[Message]:
    if not context_msgs:
        return list(task_input) if not isinstance(task_input, str) else task_input
    if isinstance(task_input, str):
        return [*context_msgs, Message(role="user", content=task_input)]
    return [*context_msgs, *task_input]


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
    context: ContextInput | None = None,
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
    ctx_msgs = _normalize_context(context)

    @tool(name=name, description=description, requires_approval=requires_approval)
    async def _invoke_agent(task: str) -> Any:
        try:
            result = await agent.run(_merge_input_with_context(task, ctx_msgs))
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


def _to_delegation_result(agent_name: str, result: AgentResult) -> DelegationResult:
    return DelegationResult(
        agent_name=agent_name,
        run_id=getattr(result, "run_id", None),
        content=result.content,
        parsed_output=result.parsed_output,
        iterations=result.iterations,
        tool_executions=result.tool_executions,
        termination_reason=result.termination_reason,
    )


def _format_handoff_input(prev: DelegationResult) -> str:
    if prev.parsed_output is not None:
        if isinstance(prev.parsed_output, BaseModel):
            return prev.parsed_output.model_dump_json()
        if isinstance(prev.parsed_output, str):
            return prev.parsed_output
        return json.dumps(prev.parsed_output, default=str)
    return prev.content or ""


async def _invoke_delegated(
    agent: RunnableAgent,
    agent_name: str,
    task_input: str | Sequence[Message],
) -> DelegationResult:
    try:
        result = await agent.run(task_input)
    except (asyncio.CancelledError, GeneratorExit):
        raise
    except DelegationError:
        raise
    except Exception as exc:
        raise DelegationError(agent_name, str(exc), cause=exc) from exc

    if result.termination_reason == "awaiting_approval":
        raise DelegationError(
            agent_name,
            "paused awaiting approval; cannot complete delegated execution.",
        )
    return _to_delegation_result(agent_name, result)


async def run_parallel_agents(
    tasks: Sequence[
        tuple[RunnableAgent, str | Sequence[Message]]
        | tuple[RunnableAgent, str | Sequence[Message], ContextInput | None]
    ],
    *,
    max_concurrency: int | None = None,
    context: ContextInput | None = None,
) -> list[DelegationResult]:
    """Execute (agent, input[, context]) tasks concurrently, preserving input order.

    Uses a bounded worker pool when ``max_concurrency`` is set to avoid unbounded
    task creation. Fails fast on the first error, cancelling and awaiting any
    remaining worker tasks before raising ``DelegationError``.
    """
    if max_concurrency is not None and (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ValueError("max_concurrency must be at least 1 or None.")
    shared_ctx = _normalize_context(context)
    if not tasks:
        return []

    validated: list[tuple[int, RunnableAgent, str | Sequence[Message]]] = []
    for idx, item in enumerate(tasks):
        if not isinstance(item, tuple) or len(item) not in (2, 3):
            raise TypeError(
                f"Task at index {idx} must be a (RunnableAgent, input[, context]) tuple."
            )
        if len(item) == 2:
            agent, task_input = item
            item_ctx: tuple[Message, ...] = ()
        else:
            agent, task_input, raw_ctx = item
            item_ctx = _normalize_context(raw_ctx)
        if not isinstance(agent, RunnableAgent):
            raise TypeError(
                f"Task at index {idx} expected RunnableAgent, got {type(agent).__name__}."
            )
        combined_ctx = (*shared_ctx, *item_ctx)
        validated.append(
            (idx, agent, _merge_input_with_context(task_input, combined_ctx))
        )

    results: list[DelegationResult | None] = [None] * len(validated)
    worker_count = (
        len(validated)
        if max_concurrency is None
        else min(max_concurrency, len(validated))
    )
    queue_iter = iter(validated)

    async def _worker() -> None:
        for idx, agent, task_input in queue_iter:
            results[idx] = await _invoke_delegated(
                agent, f"agent_{idx}", task_input
            )

    workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
    try:
        await asyncio.gather(*workers)
    except BaseException:
        for w in workers:
            if not w.done():
                w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        raise

    return [r for r in results if r is not None]


async def run_sequential_agents(
    tasks: Sequence[
        RunnableAgent
        | tuple[
            RunnableAgent,
            str | Sequence[Message] | Callable[[DelegationResult | None], str | Sequence[Message]] | None,
        ]
    ],
    *,
    context: ContextInput | None = None,
) -> list[DelegationResult]:
    """Execute agents sequentially, handing off each result to the next agent.

    Each entry may be ``(agent, input)``, ``(agent, formatter_fn)``, or ``agent``
    (for steps after the first, automatically receiving the previous step's
    structured ``parsed_output`` or text ``content``). Optional ``context`` is
    prepended to each step without mutating caller-owned data. Stops on failure.
    """
    shared_ctx = _normalize_context(context)
    if not tasks:
        return []

    results: list[DelegationResult] = []
    prev: DelegationResult | None = None

    for idx, item in enumerate(tasks):
        if isinstance(item, tuple):
            if len(item) != 2:
                raise TypeError(
                    f"Sequential task at index {idx} must be an agent or (agent, input) tuple."
                )
            agent, raw_input = item
        else:
            agent, raw_input = item, None

        if not isinstance(agent, RunnableAgent):
            raise TypeError(
                f"Task at index {idx} expected RunnableAgent, got {type(agent).__name__}."
            )

        if callable(raw_input):
            task_input = raw_input(prev)
        elif raw_input is not None:
            task_input = raw_input
        elif prev is not None:
            task_input = _format_handoff_input(prev)
        else:
            raise ValueError(
                "First sequential task must provide an explicit input."
            )

        res = await _invoke_delegated(
            agent,
            f"agent_{idx}",
            _merge_input_with_context(task_input, shared_ctx),
        )
        results.append(res)
        prev = res

    return results
