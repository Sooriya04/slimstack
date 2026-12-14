"""Minimal agent composition, coordination, and delegation safety for SlimStack."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from slimstack.tools.decorators import Tool, tool
from slimstack.types.messages import Message

if TYPE_CHECKING:
    from slimstack.agents import AgentResult
    from slimstack.events import CallbackLike

ContextInput = Sequence[Message] | Mapping[str, Any] | str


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


class DelegationPolicy(BaseModel):
    """Safety and budget limits for multi-agent delegation trees.

    Depth semantics: root execution is depth 0; each nested delegation increments
    depth by 1. ``None`` fields mean unlimited.
    """

    model_config = ConfigDict(frozen=True)

    max_depth: int | None = Field(default=None, ge=1)
    max_delegated_tasks: int | None = Field(default=None, ge=1)
    run_timeout: float | None = Field(default=None, gt=0)

    @field_validator("max_depth", "max_delegated_tasks", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Delegation limit must be a positive integer, not bool.")
        return value

    @field_validator("run_timeout", mode="before")
    @classmethod
    def _validate_timeout(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("run_timeout must be a positive finite number, not bool.")
        if value is not None and (
            not isinstance(value, (int, float)) or not math.isfinite(value)
        ):
            raise ValueError("run_timeout must be a positive finite number or None.")
        return value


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
    """Raised when a delegated child agent fails or violates delegation limits."""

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


@dataclass
class _DelegationBudget:
    """Shared atomic task counter for a delegation tree (no await during reserve)."""

    count: int = 0
    max_tasks: int | None = None

    def reserve(self, agent_name: str) -> None:
        if self.max_tasks is not None and self.count >= self.max_tasks:
            raise DelegationError(
                agent_name,
                f"Maximum delegated tasks ({self.max_tasks}) exceeded.",
            )
        self.count += 1


@dataclass(frozen=True)
class _DelegationContext:
    depth: int = 0
    ancestry: frozenset[int] = frozenset()
    policy: DelegationPolicy | None = None
    budget: _DelegationBudget | None = None
    deadline: float | None = None
    parent_run_id: str | None = None


_delegation_context: ContextVar[_DelegationContext | None] = ContextVar(
    "slimstack_delegation_context",
    default=None,
)


def _get_delegation_context() -> _DelegationContext | None:
    return _delegation_context.get()


def _merge_deadlines(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _merge_policies(
    parent: DelegationPolicy | None,
    override: DelegationPolicy | None,
) -> DelegationPolicy | None:
    if parent is None:
        return override
    if override is None:
        return parent
    return DelegationPolicy(
        max_depth=_merge_optional_min_int(parent.max_depth, override.max_depth),
        max_delegated_tasks=_merge_optional_min_int(
            parent.max_delegated_tasks, override.max_delegated_tasks
        ),
        run_timeout=_merge_deadlines(parent.run_timeout, override.run_timeout),
    )


def _merge_optional_min_int(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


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
    *,
    policy: DelegationPolicy | None = None,
) -> DelegationResult:
    from slimstack.agents import AgentTimeoutError

    loop = asyncio.get_running_loop()
    parent_ctx = _delegation_context.get()
    eff_policy = _merge_policies(
        parent_ctx.policy if parent_ctx is not None else None,
        policy,
    )
    policy_deadline = (
        loop.time() + eff_policy.run_timeout
        if eff_policy is not None and eff_policy.run_timeout is not None
        else None
    )
    eff_deadline = _merge_deadlines(
        parent_ctx.deadline if parent_ctx is not None else None,
        policy_deadline,
    )

    if eff_deadline is not None and eff_deadline - loop.time() <= 0:
        raise AgentTimeoutError("Delegated execution deadline already exceeded.")

    current_depth = parent_ctx.depth if parent_ctx is not None else 0
    next_depth = current_depth + 1
    if eff_policy is not None and eff_policy.max_depth is not None:
        if next_depth > eff_policy.max_depth:
            raise DelegationError(
                agent_name,
                f"Maximum delegation depth ({eff_policy.max_depth}) exceeded.",
            )

    ancestry = parent_ctx.ancestry if parent_ctx is not None else frozenset()
    agent_id = id(agent)
    if agent_id in ancestry:
        raise DelegationError(
            agent_name,
            "Circular delegation detected.",
        )

    if (
        parent_ctx is not None
        and parent_ctx.budget is not None
        and parent_ctx.budget.max_tasks is not None
    ):
        budget: _DelegationBudget | None = parent_ctx.budget
    elif eff_policy is not None and eff_policy.max_delegated_tasks is not None:
        budget = _DelegationBudget(max_tasks=eff_policy.max_delegated_tasks)
    elif parent_ctx is not None:
        budget = parent_ctx.budget
    else:
        budget = None
    if budget is not None:
        budget.reserve(agent_name)

    child_ctx = _DelegationContext(
        depth=next_depth,
        ancestry=ancestry | {agent_id},
        policy=eff_policy,
        budget=budget,
        deadline=eff_deadline,
        parent_run_id=parent_ctx.parent_run_id if parent_ctx is not None else None,
    )
    token = _delegation_context.set(child_ctx)
    try:
        coro = agent.run(task_input)
        if eff_deadline is not None:
            remaining = eff_deadline - loop.time()
            if remaining <= 0:
                if asyncio.iscoroutine(coro):
                    coro.close()
                raise AgentTimeoutError("Delegated execution deadline already exceeded.")
            try:
                result = await asyncio.wait_for(coro, timeout=remaining)
            except asyncio.TimeoutError:
                raise AgentTimeoutError(
                    f"Delegated agent '{agent_name}' timed out."
                ) from None
        else:
            result = await coro
    except (asyncio.CancelledError, GeneratorExit, AgentTimeoutError):
        raise
    except DelegationError:
        raise
    except Exception as exc:
        raise DelegationError(agent_name, str(exc), cause=exc) from exc
    finally:
        _delegation_context.reset(token)

    if result.termination_reason == "awaiting_approval":
        raise DelegationError(
            agent_name,
            "paused awaiting approval; cannot complete delegated execution.",
        )
    return _to_delegation_result(agent_name, result)


def agent_as_tool(
    agent: RunnableAgent,
    name: str,
    description: str,
    *,
    requires_approval: bool = False,
    return_result: bool = False,
    context: ContextInput | None = None,
    policy: DelegationPolicy | None = None,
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
    if policy is not None and not isinstance(policy, DelegationPolicy):
        raise TypeError("policy must be a DelegationPolicy or None.")
    ctx_msgs = _normalize_context(context)

    @tool(name=name, description=description, requires_approval=requires_approval)
    async def _invoke_agent(task: str) -> Any:
        delegated = await _invoke_delegated(
            agent,
            name,
            _merge_input_with_context(task, ctx_msgs),
            policy=policy,
        )
        if return_result:
            return delegated
        if delegated.parsed_output is not None:
            return delegated.parsed_output
        return delegated.content or ""

    return _invoke_agent


def _ensure_tree_context(
    policy: DelegationPolicy | None,
) -> tuple[_DelegationContext | None, Any]:
    """Seed a shared _DelegationContext for top-level or unbudgeted nested calls."""
    parent_ctx = _delegation_context.get()
    if parent_ctx is not None:
        if (
            policy is not None
            and policy.max_delegated_tasks is not None
            and (parent_ctx.budget is None or parent_ctx.budget.max_tasks is None)
        ):
            loop = asyncio.get_running_loop()
            eff_policy = _merge_policies(parent_ctx.policy, policy)
            policy_deadline = (
                loop.time() + policy.run_timeout if policy.run_timeout is not None else None
            )
            ctx = _DelegationContext(
                depth=parent_ctx.depth,
                ancestry=parent_ctx.ancestry,
                policy=eff_policy,
                budget=_DelegationBudget(max_tasks=policy.max_delegated_tasks),
                deadline=_merge_deadlines(parent_ctx.deadline, policy_deadline),
                parent_run_id=parent_ctx.parent_run_id,
            )
            return ctx, _delegation_context.set(ctx)
        return None, None
    if policy is None:
        return None, None
    loop = asyncio.get_running_loop()
    deadline = loop.time() + policy.run_timeout if policy.run_timeout is not None else None
    ctx = _DelegationContext(
        depth=0,
        ancestry=frozenset(),
        policy=policy,
        budget=_DelegationBudget(max_tasks=policy.max_delegated_tasks),
        deadline=deadline,
    )
    return ctx, _delegation_context.set(ctx)


async def run_parallel_agents(
    tasks: Sequence[
        tuple[RunnableAgent, str | Sequence[Message]]
        | tuple[RunnableAgent, str | Sequence[Message], ContextInput | None]
    ],
    *,
    max_concurrency: int | None = None,
    context: ContextInput | None = None,
    policy: DelegationPolicy | None = None,
) -> list[DelegationResult]:
    """Execute (agent, input[, context]) tasks concurrently, preserving input order.

    Uses a bounded worker pool when ``max_concurrency`` is set to avoid unbounded
    task creation. Fails fast on the first error, cancelling and awaiting any
    remaining worker tasks before raising.
    """
    if max_concurrency is not None and (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ValueError("max_concurrency must be at least 1 or None.")
    if policy is not None and not isinstance(policy, DelegationPolicy):
        raise TypeError("policy must be a DelegationPolicy or None.")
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

    _, token = _ensure_tree_context(policy)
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
                agent, f"agent_{idx}", task_input, policy=policy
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
    finally:
        if token is not None:
            _delegation_context.reset(token)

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
    policy: DelegationPolicy | None = None,
) -> list[DelegationResult]:
    """Execute agents sequentially, handing off each result to the next agent.

    Each entry may be ``(agent, input)``, ``(agent, formatter_fn)``, or ``agent``
    (for steps after the first, automatically receiving the previous step's
    structured ``parsed_output`` or text ``content``). Optional ``context`` is
    prepended to each step without mutating caller-owned data. Stops on failure.
    """
    if policy is not None and not isinstance(policy, DelegationPolicy):
        raise TypeError("policy must be a DelegationPolicy or None.")
    shared_ctx = _normalize_context(context)
    if not tasks:
        return []

    _, token = _ensure_tree_context(policy)
    results: list[DelegationResult] = []
    prev: DelegationResult | None = None

    try:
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
                policy=policy,
            )
            results.append(res)
            prev = res
    finally:
        if token is not None:
            _delegation_context.reset(token)

    return results
