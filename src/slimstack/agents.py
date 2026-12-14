"""Lightweight agent execution loop for SlimStack."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict

from slimstack._http import _validate_timeout
from slimstack.checkpoints import (
    CHECKPOINT_VERSION,
    AgentState,
    CheckpointError,
    CheckpointStatus,
    CheckpointStore,
    InterruptedRunState,
    RunRecoveryInfo,
    _utc_now_iso,
    assess_run_recovery,
    build_tool_schema_hashes,
    validate_checkpoint_transition,
    verify_checkpoint_tools,
)
from slimstack.context import (
    load_memory_messages,
    merge_memory_history,
    persist_memory_turn,
    reduce_context,
    validate_memory,
)
from slimstack.events import (
    AgentEndEvent,
    AgentStartEvent,
    CallbackLike,
    ExecutionStatus,
    IterationEvent,
    ModelEndEvent,
    ModelStartEvent,
    OutputCorrectionEvent,
    ToolEndEvent,
    ToolErrorEvent,
    ToolStartEvent,
    _aemit_event,
    _callback_handlers,
    _resolve_callbacks,
)
from slimstack.hitl import (
    ApprovalPolicy,
    ApprovalRequest,
    ApprovalResponse,
    PendingExecution,
    PendingToolCall,
    validate_pending_decisions,
)
from slimstack.models import Model, ModelTimeoutError
from slimstack.multi_agent import (
    DelegationPolicy,
    _DelegationBudget,
    _DelegationContext,
    _delegation_context,
    _get_delegation_context,
    _merge_deadlines,
    _merge_policies,
    agent_as_tool,
)
from slimstack.parsers.base import OutputParser, OutputParserError
from slimstack.parsers.config import OutputConfig, resolve_output_config
from slimstack.tokens import ContextBudgetExceededError, TokenCounter
from slimstack.tools.decorators import Tool
from slimstack.tools.registry import ToolRegistry
from slimstack.types.engine import ModelResponse, StreamChunk, Usage
from slimstack.types.messages import Message, ToolCall


TerminationReason = Literal[
    "completed",
    "max_iterations",
    "max_tool_executions",
    "deadline_exceeded",
    "awaiting_approval",
    "cancelled",
]


class AgentTimeoutError(TimeoutError):
    """Exception raised when an Agent run exceeds its configured run_timeout or deadline."""

    reason: TerminationReason = "deadline_exceeded"


class AgentTerminationError(RuntimeError):
    """Base exception raised when an Agent terminates due to an execution limit."""

    def __init__(self, message: str, *, reason: TerminationReason) -> None:
        super().__init__(message)
        self.reason = reason


class MaxIterationsError(AgentTerminationError):
    """Exception raised when an Agent reaches max_iterations with raise_on_max_iterations=True."""

    def __init__(self, max_iterations: int) -> None:
        super().__init__(
            f"Agent exceeded max_iterations ({max_iterations}).",
            reason="max_iterations",
        )
        self.max_iterations = max_iterations


class MaxToolExecutionsError(AgentTerminationError):
    """Exception raised when requested tool calls would exceed max_tool_executions."""

    def __init__(self, limit: int, executed: int, requested: int) -> None:
        super().__init__(
            f"Tool execution limit ({limit}) would be exceeded "
            f"(executed={executed}, requested={requested}).",
            reason="max_tool_executions",
        )
        self.limit = limit
        self.executed = executed
        self.requested = requested


class AgentResult(BaseModel):
    """The outcome and conversation history of an agent execution loop."""

    model_config = ConfigDict(frozen=True)

    response: ModelResponse
    messages: tuple[Message, ...]
    iterations: int
    max_iterations_reached: bool = False
    termination_reason: TerminationReason = "completed"
    tool_executions: int = 0
    parsed_output: Any = None
    output_corrections: int = 0
    pending_approval: ApprovalRequest | None = None
    pending_state: PendingExecution | None = None
    run_id: str | None = None

    @property
    def awaiting_approval(self) -> bool:
        """Whether execution paused awaiting tool-call approval."""
        return self.termination_reason == "awaiting_approval"

    @property
    def message(self) -> Message:
        """The final assistant message."""
        return self.response.message

    @property
    def content(self) -> str | None:
        """The text content of the final assistant message."""
        return self.response.message.content


class Agent:
    """Lightweight autonomous agent execution loop."""

    def __init__(
        self,
        model: Model,
        tools: ToolRegistry | Sequence[Tool | Callable[..., Any]] | None = None,
        system_prompt: str | None = None,
        max_iterations: int = 10,
        max_tool_concurrency: int | None = None,
        max_context_tokens: int | None = None,
        reserve_output_tokens: int = 0,
        token_counter: TokenCounter | None = None,
        memory: Any | None = None,
        model_timeout: float | None = None,
        tool_timeout: float | None = None,
        run_timeout: float | None = None,
        max_tool_executions: int | None = None,
        deadline: float | None = None,
        raise_on_max_iterations: bool = False,
        callbacks: Sequence[CallbackLike] | None = None,
        output_config: OutputConfig | None = None,
        output_type: type[BaseModel] | None = None,
        parser: OutputParser[Any] | None = None,
        approval_policy: ApprovalPolicy | None = None,
        checkpoint_store: CheckpointStore | None = None,
        delegation_policy: DelegationPolicy | None = None,
    ) -> None:
        self.model = model
        if isinstance(tools, ToolRegistry):
            self.tools: ToolRegistry = tools
        elif tools:
            self.tools = ToolRegistry(tools)
        else:
            self.tools = ToolRegistry()

        self.system_prompt = system_prompt
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        self.max_iterations = max_iterations
        if max_tool_concurrency is not None and max_tool_concurrency < 1:
            raise ValueError("max_tool_concurrency must be at least 1.")
        self.max_tool_concurrency = max_tool_concurrency

        if max_context_tokens is not None and (
            isinstance(max_context_tokens, bool)
            or not isinstance(max_context_tokens, int)
            or max_context_tokens <= 0
        ):
            raise ValueError("max_context_tokens must be a positive integer or None.")
        if (
            isinstance(reserve_output_tokens, bool)
            or not isinstance(reserve_output_tokens, int)
            or reserve_output_tokens < 0
        ):
            raise ValueError("reserve_output_tokens must be a non-negative integer.")
        if max_context_tokens is not None and reserve_output_tokens >= max_context_tokens:
            raise ValueError(
                "reserve_output_tokens must be less than max_context_tokens so "
                "available input budget is positive."
            )
        if token_counter is not None and not callable(token_counter):
            raise TypeError("token_counter must be callable or None.")
        validate_memory(memory)

        self.max_context_tokens = max_context_tokens
        self.reserve_output_tokens = reserve_output_tokens
        self.token_counter = token_counter
        self.memory = memory
        self.model_timeout = _validate_timeout(model_timeout, "model_timeout")
        self.tool_timeout = _validate_timeout(tool_timeout, "tool_timeout")
        self.run_timeout = _validate_timeout(run_timeout, "run_timeout")
        if max_tool_executions is not None and (
            isinstance(max_tool_executions, bool)
            or not isinstance(max_tool_executions, int)
            or max_tool_executions < 0
        ):
            raise ValueError("max_tool_executions must be a non-negative integer or None.")
        if deadline is not None and (
            isinstance(deadline, bool)
            or not isinstance(deadline, (int, float))
            or not math.isfinite(deadline)
        ):
            raise ValueError("deadline must be a finite monotonic timestamp or None.")
        self.max_tool_executions = max_tool_executions
        self.deadline = float(deadline) if deadline is not None else None
        self.raise_on_max_iterations = bool(raise_on_max_iterations)
        self.callbacks = _resolve_callbacks(callbacks)
        self.output_config = resolve_output_config(
            output_config=output_config,
            output_type=output_type,
            parser=parser,
        )
        if approval_policy is not None and not isinstance(approval_policy, ApprovalPolicy):
            raise TypeError("approval_policy must implement ApprovalPolicy or be None.")
        if checkpoint_store is not None and not (
            isinstance(checkpoint_store, CheckpointStore)
            or all(
                callable(getattr(checkpoint_store, m, None))
                for m in ("save", "load", "delete")
            )
        ):
            raise TypeError("checkpoint_store must implement CheckpointStore or be None.")
        if delegation_policy is not None and not isinstance(
            delegation_policy, DelegationPolicy
        ):
            raise TypeError("delegation_policy must be a DelegationPolicy or None.")
        self.approval_policy = approval_policy
        self.checkpoint_store = checkpoint_store
        self.delegation_policy = delegation_policy
        self._consumed_pauses: set[str] = set()
        self._consumed_pause_order: deque[str] = deque()
        self._resume_locks: dict[str, asyncio.Lock] = {}
        self._resume_lock_refs: dict[str, int] = {}

    def _mark_pause_consumed(self, pause_id: str) -> None:
        if pause_id in self._consumed_pauses:
            return
        if len(self._consumed_pause_order) >= 4096:
            oldest = self._consumed_pause_order.popleft()
            self._consumed_pauses.discard(oldest)
        self._consumed_pauses.add(pause_id)
        self._consumed_pause_order.append(pause_id)

    @asynccontextmanager
    async def _acquire_run_lock(self, run_id: str) -> AsyncIterator[None]:
        lock = self._resume_locks.setdefault(run_id, asyncio.Lock())
        self._resume_lock_refs[run_id] = self._resume_lock_refs.get(run_id, 0) + 1
        try:
            async with lock:
                yield
        finally:
            remaining = self._resume_lock_refs.get(run_id, 1) - 1
            if remaining <= 0:
                self._resume_lock_refs.pop(run_id, None)
                self._resume_locks.pop(run_id, None)
            else:
                self._resume_lock_refs[run_id] = remaining

    @property
    def available_input_tokens(self) -> int | None:
        """Maximum estimated input tokens permitted, or None if unbounded."""
        if self.max_context_tokens is None:
            return None
        return self.max_context_tokens - self.reserve_output_tokens

    def _prepare_context(
        self,
        history: Sequence[Message],
        tool_schemas: Sequence[dict[str, Any]] | None,
        fallback_history: Sequence[Message] | None = None,
    ) -> list[Message]:
        if self.max_context_tokens is None:
            return list(history)
        try:
            return reduce_context(
                history,
                max_context_tokens=self.max_context_tokens,
                reserve_output_tokens=self.reserve_output_tokens,
                tools=tool_schemas,
                token_counter=self.token_counter,
            )
        except ContextBudgetExceededError:
            if fallback_history is not None and len(fallback_history) < len(history):
                return reduce_context(
                    fallback_history,
                    max_context_tokens=self.max_context_tokens,
                    reserve_output_tokens=self.reserve_output_tokens,
                    tools=tool_schemas,
                    token_counter=self.token_counter,
                )
            raise

    def _split_caller_history(
        self, input_or_messages: str | Sequence[Message]
    ) -> tuple[list[Message], list[Message]]:
        if isinstance(input_or_messages, str):
            caller_msgs = [Message(role="user", content=input_or_messages)]
        else:
            caller_msgs = list(input_or_messages)

        if not caller_msgs:
            raise ValueError("Cannot run agent with empty message history.")

        leading_sys: list[Message] = []
        idx = 0
        while idx < len(caller_msgs) and caller_msgs[idx].role == "system":
            leading_sys.append(caller_msgs[idx])
            idx += 1

        if not leading_sys and self.system_prompt:
            leading_sys.append(Message(role="system", content=self.system_prompt))

        return leading_sys, caller_msgs[idx:]

    async def _init_run_history(
        self, input_or_messages: str | Sequence[Message]
    ) -> tuple[list[Message], list[Message], list[Message]]:
        """Build initial working history, fallback history, and new turn messages to persist."""
        leading_sys, caller_non_sys = self._split_caller_history(input_or_messages)
        if self.memory is None:
            full = [*leading_sys, *caller_non_sys]
            return full, full, list(caller_non_sys)

        mem_msgs = await load_memory_messages(self.memory)
        full, without_mem_sys = merge_memory_history(leading_sys, mem_msgs, caller_non_sys)
        return full, without_mem_sys, list(caller_non_sys)

    @staticmethod
    def _reconstruct_tool_calls(
        accum: dict[int, dict[str, Any]],
    ) -> tuple[ToolCall, ...] | None:
        if not accum:
            return None
        calls: list[ToolCall] = []
        for idx in sorted(accum):
            entry = accum[idx]
            raw_args = "".join(entry["args"]) or "{}"
            try:
                parsed = json.loads(raw_args)
                arguments = parsed if isinstance(parsed, dict) else {"raw": parsed}
            except Exception:
                arguments = {"raw": raw_args}
            calls.append(
                ToolCall(
                    id=entry["id"] or f"call_{idx}",
                    name=entry["name"],
                    arguments=arguments,
                )
            )
        return tuple(calls)

    async def _evaluate_approval(
        self,
        tool_calls: Sequence[ToolCall],
        *,
        run_id: str,
        iteration: int,
    ) -> ApprovalRequest | None:
        """Evaluate approval policy for any approval-required tool calls.

        Returns an ``ApprovalRequest`` when execution must pause, or ``None``
        when all tool calls are authorized to execute.
        """
        pending_calls: list[PendingToolCall] = []
        for tc in tool_calls:
            registered = self.tools.get(tc.name)
            if registered is not None and registered.requires_approval:
                pending_calls.append(
                    PendingToolCall(
                        tool_call=tc,
                        tool_name=tc.name,
                        arguments=dict(tc.arguments),
                        requires_approval=True,
                    )
                )

        if not pending_calls:
            return None

        request = ApprovalRequest(
            run_id=run_id,
            iteration=iteration,
            pending_calls=tuple(pending_calls),
        )
        if self.approval_policy is None:
            return request

        decisions = await self.approval_policy.evaluate(request)
        if decisions is None:
            return request

        if isinstance(decisions, (str, bytes)) or not isinstance(decisions, Sequence):
            raise ValueError("ApprovalPolicy.evaluate must return a Sequence of ApprovalResponse or None.")

        pending_ids = {p.tool_call.id for p in pending_calls}
        seen_ids: set[str] = set()
        all_approved = True

        for resp in decisions:
            if not isinstance(resp, ApprovalResponse):
                raise ValueError(
                    f"Expected ApprovalResponse from ApprovalPolicy, got {type(resp).__name__}."
                )
            if resp.tool_call_id not in pending_ids:
                raise ValueError(
                    f"Unexpected tool_call_id {resp.tool_call_id!r} in approval response."
                )
            if resp.tool_call_id in seen_ids:
                raise ValueError(
                    f"Duplicate approval decision for tool_call_id {resp.tool_call_id!r}."
                )
            seen_ids.add(resp.tool_call_id)
            if resp.decision != "approve":
                all_approved = False

        missing = pending_ids - seen_ids
        if missing:
            raise ValueError(
                f"Missing approval decisions for tool_call_ids: {sorted(missing)}."
            )

        return None if all_approved else request

    async def _execute_tool_calls(
        self,
        tool_calls: Sequence[ToolCall],
        *,
        iteration: int = 1,
        run_id: str = "",
    ) -> list[Message]:
        """Execute tool calls concurrently, emitting tool lifecycle events and preserving order."""

        async def _execute_one(tc: ToolCall) -> Message:
            await _aemit_event(
                ToolStartEvent(
                    run_id=run_id,
                    tool_name=tc.name,
                    tool_call_id=tc.id,
                    iteration=iteration,
                    arguments=dict(tc.arguments),
                )
            )
            t0 = time.perf_counter()
            result = await self.tools.aexecute(tc, timeout=self.tool_timeout)
            duration_ms = (time.perf_counter() - t0) * 1000.0
            if result.success:
                await _aemit_event(
                    ToolEndEvent(
                        run_id=run_id,
                        tool_name=tc.name,
                        tool_call_id=tc.id,
                        iteration=iteration,
                        result=result.content,
                        duration_ms=duration_ms,
                    )
                )
            else:
                await _aemit_event(
                    ToolErrorEvent(
                        run_id=run_id,
                        tool_name=tc.name,
                        tool_call_id=tc.id,
                        iteration=iteration,
                        error=result.error or result.content,
                        duration_ms=duration_ms,
                    )
                )
            return result.to_message()

        if self.max_tool_concurrency is None:
            return list(await asyncio.gather(*(_execute_one(tc) for tc in tool_calls)))

        semaphore = asyncio.Semaphore(self.max_tool_concurrency)

        async def _run_bounded(tc: ToolCall) -> Message:
            async with semaphore:
                return await _execute_one(tc)

        return list(await asyncio.gather(*(_run_bounded(tc) for tc in tool_calls)))

    def _resolve_run_deadline(self) -> float | None:
        loop = asyncio.get_running_loop()
        candidates: list[float] = []
        if self.run_timeout is not None:
            candidates.append(loop.time() + self.run_timeout)
        if self.deadline is not None:
            candidates.append(self.deadline)
        ctx = _get_delegation_context()
        if ctx is not None and ctx.deadline is not None:
            candidates.append(ctx.deadline)
        return min(candidates) if candidates else None

    def _check_tool_execution_budget(
        self,
        executed_tools: int,
        tool_calls: Sequence[ToolCall],
    ) -> None:
        if (
            self.max_tool_executions is not None
            and executed_tools + len(tool_calls) > self.max_tool_executions
        ):
            raise MaxToolExecutionsError(
                limit=self.max_tool_executions,
                executed=executed_tools,
                requested=len(tool_calls),
            )

    def _build_model_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if "response_format" in kwargs or self.output_config is None:
            return kwargs
        rf = self.output_config.to_response_format()
        if rf is None:
            return kwargs
        return {**kwargs, "response_format": rf}

    async def _call_model_turn(
        self,
        request_history: Sequence[Message],
        tool_schemas: list[dict[str, Any]] | None,
        model_kwargs: dict[str, Any],
        *,
        run_id: str,
        iteration: int,
    ) -> ModelResponse:
        await _aemit_event(
            ModelStartEvent(
                run_id=run_id,
                model=self.model.model_name,
                iteration=iteration,
                message_count=len(request_history),
                stream=False,
            )
        )
        coro = self.model.agenerate(
            list(request_history),
            tools=tool_schemas,
            **model_kwargs,
        )
        if self.model_timeout is not None:
            try:
                response = await asyncio.wait_for(coro, timeout=self.model_timeout)
            except asyncio.TimeoutError:
                raise ModelTimeoutError(
                    f"Agent model call timed out after {self.model_timeout}s."
                ) from None
        else:
            response = await coro
        await _aemit_event(
            ModelEndEvent(
                run_id=run_id,
                model=self.model.model_name,
                iteration=iteration,
                stream=False,
                usage=response.usage,
            )
        )
        return response

    async def _parse_and_correct_output(
        self,
        history: list[Message],
        turn_messages: list[Message],
        last_response: ModelResponse,
        model_kwargs: dict[str, Any],
        *,
        run_id: str,
        iteration: int,
    ) -> tuple[ModelResponse, Any, int]:
        if self.output_config is None:
            return last_response, None, 0

        parser = self.output_config.resolve_parser()
        raw_text = last_response.message.content or ""
        try:
            return last_response, parser.parse(raw_text), 0
        except OutputParserError as initial_exc:
            if self.output_config.max_retries == 0:
                raise

            instructions = parser.get_format_instructions()
            current_response = last_response
            current_exc: OutputParserError = initial_exc
            correction_history = list(history)

            for attempt in range(1, self.output_config.max_retries + 1):
                prompt_parts = [
                    "Your previous response could not be parsed or validated.",
                    f"Error: {current_exc}",
                    f"Previous output:\n{current_exc.raw_output if current_exc.raw_output is not None else ''}",
                ]
                if instructions:
                    prompt_parts.append(f"Format instructions:\n{instructions}")
                prompt_parts.append("Please return a corrected response only.")

                correction_history.append(
                    Message(role="user", content="\n\n".join(prompt_parts))
                )
                request_history = self._prepare_context(correction_history, None)
                current_response = await self._call_model_turn(
                    request_history,
                    None,  # never trigger tool calls during output correction
                    model_kwargs,
                    run_id=run_id,
                    iteration=iteration,
                )
                correction_history.append(current_response.message)
                candidate_text = current_response.message.content or ""

                try:
                    parsed = parser.parse(candidate_text)
                    await _aemit_event(
                        OutputCorrectionEvent(
                            run_id=run_id,
                            iteration=iteration,
                            attempt=attempt,
                            error=str(current_exc),
                            succeeded=True,
                        )
                    )
                    history[-1] = current_response.message
                    turn_messages[-1] = current_response.message
                    return current_response, parsed, attempt
                except OutputParserError as retry_exc:
                    await _aemit_event(
                        OutputCorrectionEvent(
                            run_id=run_id,
                            iteration=iteration,
                            attempt=attempt,
                            error=str(retry_exc),
                            succeeded=False,
                        )
                    )
                    current_exc = retry_exc
                    if attempt == self.output_config.max_retries:
                        current_exc.original_error = initial_exc
                        raise current_exc from initial_exc

            raise initial_exc  # pragma: no cover

    def _scoped_callbacks(
        self, callbacks: Sequence[CallbackLike] | None
    ) -> tuple[Callable[[Any], Any], ...]:
        inherited = _callback_handlers.get()
        extra = _resolve_callbacks(callbacks)
        if not inherited and not extra:
            return self.callbacks
        return tuple(dict.fromkeys((*inherited, *self.callbacks, *extra)))

    async def run(
        self,
        input_or_messages: str | Sequence[Message],
        *,
        callbacks: Sequence[CallbackLike] | None = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Run the agent loop until the model returns text or a termination limit is reached."""
        scoped = self._scoped_callbacks(callbacks)
        run_deadline = self._resolve_run_deadline()
        if run_deadline is None:
            token = _callback_handlers.set(scoped)
            try:
                return await self._run_loop(input_or_messages, **kwargs)
            finally:
                _callback_handlers.reset(token)

        remaining = run_deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise AgentTimeoutError("Agent execution deadline already exceeded.")
        token = _callback_handlers.set(scoped)
        try:
            return await asyncio.wait_for(
                self._run_loop(input_or_messages, **kwargs),
                timeout=remaining,
            )
        except asyncio.TimeoutError:
            raise AgentTimeoutError(
                "Agent execution timed out before completion."
            ) from None
        finally:
            _callback_handlers.reset(token)

    def as_tool(
        self,
        name: str,
        description: str,
        *,
        requires_approval: bool = False,
        return_result: bool = False,
        context: Sequence[Message] | Mapping[str, Any] | str | None = None,
        policy: DelegationPolicy | None = None,
    ) -> Tool:
        """Expose this Agent as a standard Tool for composition into another Agent."""
        return agent_as_tool(
            self,
            name=name,
            description=description,
            requires_approval=requires_approval,
            return_result=return_result,
            context=context,
            policy=policy,
        )

    def _extract_pending_execution(
        self,
        state: AgentResult | PendingExecution,
    ) -> PendingExecution:
        if isinstance(state, AgentResult):
            if state.pending_state is None:
                raise ValueError("AgentResult does not contain a pending execution state.")
            return state.pending_state
        if isinstance(state, PendingExecution):
            return state
        raise TypeError(
            f"Expected AgentResult or PendingExecution, got {type(state).__name__}."
        )

    def _validate_pending_decisions(
        self,
        pending: PendingExecution,
        decisions: Sequence[ApprovalResponse],
    ) -> tuple[list[ToolCall], dict[str, Message], set[str], bool]:
        """Validate decisions and edited arguments without executing tools."""
        if pending.pause_id in self._consumed_pauses:
            raise ValueError("This paused execution state has already been resolved.")
        return validate_pending_decisions(pending, decisions, self.tools)

    async def _resolve_pending_execution(
        self,
        pending: PendingExecution,
        decisions: Sequence[ApprovalResponse],
    ) -> tuple[str, ApprovalRequest | None, PendingExecution | None, list[Message] | None, int]:
        """Validate and apply human decisions to a paused PendingExecution.

        Returns ``(outcome, next_request, next_state, ordered_tool_msgs, new_tool_executions)``
        where ``outcome`` is ``"cancelled"``, ``"partial"``, or ``"resolved"``.
        """
        calls_to_execute, rejected_msgs, seen_ids, is_cancelled = (
            self._validate_pending_decisions(pending, decisions)
        )
        if is_cancelled:
            self._mark_pause_consumed(pending.pause_id)
            return ("cancelled", None, None, None, pending.tool_executions)

        new_resolved = dict(pending.resolved_results)
        new_resolved.update(rejected_msgs)
        new_tool_executions = pending.tool_executions

        if calls_to_execute:
            exec_msgs = await self._execute_tool_calls(
                calls_to_execute,
                iteration=pending.iteration,
                run_id=pending.run_id,
            )
            new_tool_executions += len(exec_msgs)
            for tc, msg in zip(calls_to_execute, exec_msgs, strict=True):
                new_resolved[tc.id] = msg

        remaining_pending = [
            p for p in pending.approval_request.pending_calls if p.tool_call.id not in seen_ids
        ]
        if remaining_pending:
            self._mark_pause_consumed(pending.pause_id)
            next_req = ApprovalRequest(
                run_id=pending.run_id,
                iteration=pending.iteration,
                pending_calls=tuple(remaining_pending),
            )
            next_state = PendingExecution(
                run_id=pending.run_id,
                iteration=pending.iteration,
                messages=pending.messages,
                turn_messages=pending.turn_messages,
                fallback_base=pending.fallback_base,
                fallback_added=pending.fallback_added,
                tool_executions=new_tool_executions,
                approval_request=next_req,
                resolved_results=new_resolved,
                model_kwargs=pending.model_kwargs,
            )
            return ("partial", next_req, next_state, None, new_tool_executions)

        # All pending calls resolved: execute any safe calls in the batch not yet resolved
        assistant_calls = pending.messages[-1].tool_calls or ()
        safe_calls = [tc for tc in assistant_calls if tc.id not in new_resolved]
        if safe_calls:
            safe_msgs = await self._execute_tool_calls(
                safe_calls,
                iteration=pending.iteration,
                run_id=pending.run_id,
            )
            new_tool_executions += len(safe_msgs)
            for tc, msg in zip(safe_calls, safe_msgs, strict=True):
                new_resolved[tc.id] = msg

        self._mark_pause_consumed(pending.pause_id)
        ordered_msgs = [new_resolved[tc.id] for tc in assistant_calls]
        return ("resolved", None, None, ordered_msgs, new_tool_executions)

    async def _run_turns(
        self,
        *,
        run_id: str,
        history: list[Message],
        fallback_base: list[Message],
        fallback_added: list[Message],
        turn_messages: list[Message],
        progress: list[int],
        tool_executions: int,
        last_response: ModelResponse | None,
        kwargs: dict[str, Any],
        seq: list[int] | None = None,
        created_at: str | None = None,
        state_ctx: dict[str, Any] | None = None,
    ) -> AgentResult:
        while progress[0] < self.max_iterations:
            progress[0] += 1
            iteration = progress[0]
            await _aemit_event(IterationEvent(run_id=run_id, iteration=iteration))
            tool_schemas = self.tools.get_schemas() if len(self.tools) > 0 else None
            request_history = self._prepare_context(
                history,
                tool_schemas,
                fallback_history=[*fallback_base, *fallback_added],
            )
            if seq is not None and created_at is not None:
                if state_ctx is not None:
                    state_ctx["pending_tool_calls"] = ()
                    state_ctx["tool_executions"] = tool_executions
                await self._save_state_checkpoint(
                    run_id=run_id,
                    seq=seq,
                    created_at=created_at,
                    status="running",
                    iteration=iteration,
                    messages=history,
                    turn_messages=turn_messages,
                    pending_tool_calls=(),
                    completed_tool_results=(),
                    tool_executions=tool_executions,
                )

            model_kwargs = self._build_model_kwargs(kwargs)
            last_response = await self._call_model_turn(
                request_history,
                tool_schemas,
                model_kwargs,
                run_id=run_id,
                iteration=iteration,
            )
            history.append(last_response.message)
            turn_messages.append(last_response.message)
            fallback_added.append(last_response.message)

            if not last_response.message.tool_calls:
                (
                    last_response,
                    parsed_output,
                    output_corrections,
                ) = await self._parse_and_correct_output(
                    history,
                    turn_messages,
                    last_response,
                    model_kwargs,
                    run_id=run_id,
                    iteration=iteration,
                )
                await persist_memory_turn(self.memory, turn_messages)
                return AgentResult(
                    response=last_response,
                    messages=tuple(history),
                    iterations=iteration,
                    max_iterations_reached=False,
                    termination_reason="completed",
                    tool_executions=tool_executions,
                    parsed_output=parsed_output,
                    output_corrections=output_corrections,
                    run_id=run_id,
                )

            tool_calls = last_response.message.tool_calls
            if seq is not None and created_at is not None:
                if state_ctx is not None:
                    state_ctx["pending_tool_calls"] = tuple(tool_calls)
                await self._save_state_checkpoint(
                    run_id=run_id,
                    seq=seq,
                    created_at=created_at,
                    status="running",
                    iteration=iteration,
                    messages=history,
                    turn_messages=turn_messages,
                    pending_tool_calls=tool_calls,
                    completed_tool_results=(),
                    tool_executions=tool_executions,
                )

            self._check_tool_execution_budget(
                tool_executions, tool_calls
            )
            pending_approval = await self._evaluate_approval(
                tool_calls,
                run_id=run_id,
                iteration=iteration,
            )
            if pending_approval is not None:
                pending_state = PendingExecution(
                    run_id=run_id,
                    iteration=iteration,
                    messages=tuple(history),
                    turn_messages=tuple(turn_messages),
                    fallback_base=tuple(fallback_base),
                    fallback_added=tuple(fallback_added),
                    tool_executions=tool_executions,
                    approval_request=pending_approval,
                    model_kwargs=model_kwargs,
                )
                await self._save_checkpoint(pending_state, status="awaiting_approval")
                if state_ctx is not None:
                    state_ctx["awaiting_approval"] = True
                return AgentResult(
                    response=last_response,
                    messages=tuple(history),
                    iterations=iteration,
                    max_iterations_reached=False,
                    termination_reason="awaiting_approval",
                    tool_executions=tool_executions,
                    pending_approval=pending_approval,
                    pending_state=pending_state,
                    run_id=run_id,
                )

            tool_msgs = await self._execute_tool_calls(
                tool_calls,
                iteration=iteration,
                run_id=run_id,
            )
            tool_executions += len(tool_msgs)
            history.extend(tool_msgs)
            turn_messages.extend(tool_msgs)
            fallback_added.extend(tool_msgs)
            if seq is not None and created_at is not None:
                if state_ctx is not None:
                    state_ctx["pending_tool_calls"] = ()
                    state_ctx["tool_executions"] = tool_executions
                await self._save_state_checkpoint(
                    run_id=run_id,
                    seq=seq,
                    created_at=created_at,
                    status="running",
                    iteration=iteration,
                    messages=history,
                    turn_messages=turn_messages,
                    pending_tool_calls=(),
                    completed_tool_results=tuple(
                        (tc.id, msg)
                        for tc, msg in zip(tool_calls, tool_msgs, strict=True)
                    ),
                    tool_executions=tool_executions,
                )

        assert last_response is not None
        if self.raise_on_max_iterations:
            raise MaxIterationsError(self.max_iterations)
        await persist_memory_turn(self.memory, turn_messages)
        return AgentResult(
            response=last_response,
            messages=tuple(history),
            iterations=progress[0],
            max_iterations_reached=True,
            termination_reason="max_iterations",
            tool_executions=tool_executions,
            run_id=run_id,
        )

    async def _run_loop(
        self,
        input_or_messages: str | Sequence[Message],
        **kwargs: Any,
    ) -> AgentResult:
        run_id = uuid.uuid4().hex
        created_at = _utc_now_iso()
        seq = [0]
        state_ctx: dict[str, Any] = {
            "history": [],
            "turn_messages": [],
            "pending_tool_calls": (),
            "tool_executions": 0,
            "awaiting_approval": False,
        }
        await _aemit_event(
            AgentStartEvent(
                run_id=run_id,
                model=self.model.model_name,
                max_iterations=self.max_iterations,
            )
        )
        progress = [0]
        status: ExecutionStatus = "failed"
        parent_ctx = _get_delegation_context()
        loop = asyncio.get_running_loop()
        own_deadline = self._resolve_run_deadline()
        policy_deadline = (
            loop.time() + self.delegation_policy.run_timeout
            if self.delegation_policy is not None
            and self.delegation_policy.run_timeout is not None
            else None
        )
        if parent_ctx is None:
            eff_policy = self.delegation_policy
            eff_deadline = _merge_deadlines(own_deadline, policy_deadline)
            eff_budget = (
                _DelegationBudget(max_tasks=eff_policy.max_delegated_tasks)
                if eff_policy is not None
                else None
            )
            child_ctx = _DelegationContext(
                depth=0,
                ancestry=frozenset({id(self)}),
                policy=eff_policy,
                budget=eff_budget,
                deadline=eff_deadline,
                parent_run_id=run_id,
            )
        else:
            eff_policy = _merge_policies(parent_ctx.policy, self.delegation_policy)
            eff_deadline = _merge_deadlines(
                parent_ctx.deadline,
                _merge_deadlines(own_deadline, policy_deadline),
            )
            eff_budget = parent_ctx.budget
            if eff_budget is None and eff_policy is not None:
                eff_budget = _DelegationBudget(max_tasks=eff_policy.max_delegated_tasks)
            child_ctx = _DelegationContext(
                depth=parent_ctx.depth,
                ancestry=parent_ctx.ancestry | {id(self)},
                policy=eff_policy,
                budget=eff_budget,
                deadline=eff_deadline,
                parent_run_id=run_id,
            )
        ctx_token = _delegation_context.set(child_ctx)
        try:
            history, fallback_base, turn_messages = await self._init_run_history(
                input_or_messages
            )
            state_ctx["history"] = history
            state_ctx["turn_messages"] = turn_messages
            result = await self._run_turns(
                run_id=run_id,
                history=history,
                fallback_base=fallback_base,
                fallback_added=[],
                turn_messages=turn_messages,
                progress=progress,
                tool_executions=0,
                last_response=None,
                kwargs=kwargs,
                seq=seq,
                created_at=created_at,
                state_ctx=state_ctx,
            )
            terminal_status: CheckpointStatus = (
                "awaiting_approval" if state_ctx["awaiting_approval"] else "completed"
            )
            await self._save_state_checkpoint(
                run_id=run_id,
                seq=seq,
                created_at=created_at,
                status=terminal_status,
                iteration=result.iterations,
                messages=result.messages,
                turn_messages=turn_messages,
                pending_tool_calls=(
                    state_ctx["pending_tool_calls"]
                    if terminal_status == "awaiting_approval"
                    else ()
                ),
                completed_tool_results=(),
                tool_executions=result.tool_executions,
            )
            status = "completed"
            return result
        except asyncio.CancelledError:
            status = "cancelled"
            try:
                await asyncio.shield(
                    self._save_state_checkpoint(
                        run_id=run_id,
                        seq=seq,
                        created_at=created_at,
                        status="cancelled",
                        iteration=progress[0],
                        messages=state_ctx["history"],
                        turn_messages=state_ctx["turn_messages"],
                        pending_tool_calls=state_ctx["pending_tool_calls"],
                        completed_tool_results=(),
                        tool_executions=state_ctx["tool_executions"],
                    )
                )
            except Exception:
                pass
            raise
        except Exception:
            status = "failed"
            try:
                await self._save_state_checkpoint(
                    run_id=run_id,
                    seq=seq,
                    created_at=created_at,
                    status="failed",
                    iteration=progress[0],
                    messages=state_ctx["history"],
                    turn_messages=state_ctx["turn_messages"],
                    pending_tool_calls=state_ctx["pending_tool_calls"],
                    completed_tool_results=(),
                    tool_executions=state_ctx["tool_executions"],
                )
            except Exception:
                pass
            raise
        finally:
            _delegation_context.reset(ctx_token)
            await _aemit_event(
                AgentEndEvent(run_id=run_id, iterations=progress[0], status=status)
            )

    def _build_agent_state(
        self,
        *,
        run_id: str,
        status: CheckpointStatus,
        iteration: int,
        messages: Sequence[Message],
        turn_messages: Sequence[Message],
        sequence: int = 0,
        pending_tool_calls: Sequence[ToolCall] = (),
        completed_tool_results: Sequence[tuple[str, Message]] | Mapping[str, Message] = (),
        tool_executions: int = 0,
        created_at: str | None = None,
    ) -> AgentState:
        """Build an immutable AgentState snapshot from active run/astream loop variables."""
        now = _utc_now_iso()
        return AgentState(
            run_id=run_id,
            sequence=sequence,
            status=status,
            iteration=iteration,
            messages=tuple(messages),
            turn_messages=tuple(turn_messages),
            pending_tool_calls=tuple(pending_tool_calls),
            completed_tool_results=completed_tool_results,  # type: ignore[arg-type]
            tool_executions=tool_executions,
            created_at=created_at or now,
            updated_at=now,
        )

    async def _save_state_checkpoint(
        self,
        *,
        run_id: str,
        seq: list[int],
        created_at: str,
        status: CheckpointStatus,
        iteration: int,
        messages: Sequence[Message],
        turn_messages: Sequence[Message],
        pending_tool_calls: Sequence[ToolCall] = (),
        completed_tool_results: Sequence[tuple[str, Message]] | Mapping[str, Message] = (),
        tool_executions: int = 0,
    ) -> AgentState | None:
        if self.checkpoint_store is None:
            return None
        save_state = getattr(self.checkpoint_store, "save_state", None)
        if not callable(save_state):
            return None
        seq[0] += 1
        state = self._build_agent_state(
            run_id=run_id,
            sequence=seq[0],
            status=status,
            iteration=iteration,
            messages=messages,
            turn_messages=turn_messages,
            pending_tool_calls=pending_tool_calls,
            completed_tool_results=completed_tool_results,
            tool_executions=tool_executions,
            created_at=created_at,
        )
        await save_state(state)
        return state

    async def load_checkpoint(self, run_id: str) -> AgentState | None:
        """Load a saved AgentState checkpoint by run_id without executing tools."""
        if self.checkpoint_store is None:
            return None
        load_state = getattr(self.checkpoint_store, "load_state", None)
        if not callable(load_state):
            return None
        return await load_state(run_id)

    async def inspect_run_recovery(
        self,
        run_id: str,
        *,
        stale_after_seconds: float = 300.0,
        now: Any = None,
    ) -> RunRecoveryInfo | None:
        """Inspect a saved AgentState checkpoint for abandonment and recovery eligibility."""
        state = await self.load_checkpoint(run_id)
        if state is None:
            return None
        return assess_run_recovery(
            state, stale_after_seconds=stale_after_seconds, now=now
        )

    async def _claim_resumable_state(
        self,
        run_id: str,
        *,
        recover_abandoned: bool = False,
    ) -> tuple[AgentState, list[int]]:
        """Load, validate, and optimistically claim an interrupted AgentState."""
        if self.checkpoint_store is None:
            raise CheckpointError("Agent has no configured checkpoint_store.")
        load_state = getattr(self.checkpoint_store, "load_state", None)
        save_state = getattr(self.checkpoint_store, "save_state", None)
        if not callable(load_state) or not callable(save_state):
            raise CheckpointError(
                "Configured checkpoint_store does not support AgentState persistence."
            )

        state = await load_state(run_id)
        if state is None:
            raise CheckpointError(f"No checkpoint found for run_id={run_id!r}.")
        if state.checkpoint_version != CHECKPOINT_VERSION:
            raise CheckpointError(
                f"Unsupported checkpoint_version {state.checkpoint_version}; "
                f"expected {CHECKPOINT_VERSION}."
            )
        if state.status == "awaiting_approval":
            raise CheckpointError(
                f"Run {run_id!r} is awaiting HITL approval; use resume_from_checkpoint()."
            )
        if state.status in ("completed", "rejected"):
            raise CheckpointError(
                f"Cannot resume terminal checkpoint with status={state.status!r}."
            )
        if state.status == "resuming" and not recover_abandoned:
            raise CheckpointError(
                f"Run {run_id!r} is already resuming; pass recover_abandoned=True "
                "only if the previous worker crashed."
            )

        claim_status: CheckpointStatus = (
            "running" if state.status == "resuming" else "resuming"
        )
        seq = [state.sequence + 1]
        claimed = self._build_agent_state(
            run_id=state.run_id,
            sequence=seq[0],
            status=claim_status,
            iteration=state.iteration,
            messages=state.messages,
            turn_messages=state.turn_messages,
            pending_tool_calls=state.pending_tool_calls,
            completed_tool_results=state.completed_tool_results,
            tool_executions=state.tool_executions,
            created_at=state.created_at,
        )
        await save_state(claimed)
        return claimed, seq

    async def _resolve_resumed_tools(
        self,
        claimed: AgentState,
        *,
        seq: list[int],
        history: list[Message],
        turn_messages: list[Message],
        fallback_base: list[Message],
        fallback_added: list[Message],
        tool_executions: int,
        state_ctx: dict[str, Any],
        model_kwargs: dict[str, Any],
        run_deadline: float | None = None,
    ) -> tuple[int, PendingExecution | None, ApprovalRequest | None]:
        """Execute any remaining pending_tool_calls on resume, reusing completed results."""
        if not claimed.pending_tool_calls:
            return tool_executions, None, None

        completed_map: dict[str, Message] = dict(claimed.completed_tool_results)
        remaining = [tc for tc in claimed.pending_tool_calls if tc.id not in completed_map]
        if remaining:
            self._check_tool_execution_budget(tool_executions, remaining)
            approval_coro = self._evaluate_approval(
                remaining, run_id=claimed.run_id, iteration=claimed.iteration
            )
            pending_approval = (
                await self._await_with_run_deadline(approval_coro, run_deadline)
                if run_deadline is not None
                else await approval_coro
            )
            if pending_approval is not None:
                pending_state = PendingExecution(
                    run_id=claimed.run_id,
                    iteration=claimed.iteration,
                    messages=tuple(history),
                    turn_messages=tuple(turn_messages),
                    fallback_base=tuple(fallback_base),
                    fallback_added=tuple(fallback_added),
                    tool_executions=tool_executions,
                    approval_request=pending_approval,
                    model_kwargs=model_kwargs,
                )
                save_coro = self._save_checkpoint(pending_state, status="awaiting_approval")
                if run_deadline is not None:
                    await self._await_with_run_deadline(save_coro, run_deadline)
                else:
                    await save_coro
                state_ctx["awaiting_approval"] = True
                return tool_executions, pending_state, pending_approval

            exec_coro = self._execute_tool_calls(
                remaining, iteration=claimed.iteration, run_id=claimed.run_id
            )
            new_msgs = (
                await self._await_with_run_deadline(exec_coro, run_deadline)
                if run_deadline is not None
                else await exec_coro
            )
            for tc, msg in zip(remaining, new_msgs, strict=True):
                completed_map[tc.id] = msg
            tool_executions += len(new_msgs)

        ordered_calls = (
            history[-1].tool_calls
            if history and history[-1].role == "assistant" and history[-1].tool_calls
            else ()
        ) or claimed.pending_tool_calls
        ordered_msgs = [
            completed_map[tc.id] for tc in ordered_calls if tc.id in completed_map
        ]
        existing_tail_ids = {
            m.tool_call_id
            for m in history[-len(ordered_calls) :]
            if m.role == "tool" and m.tool_call_id
        }
        to_append = [
            msg for msg in ordered_msgs if msg.tool_call_id not in existing_tail_ids
        ]
        if to_append:
            history.extend(to_append)
            turn_messages.extend(to_append)
            fallback_added.extend(to_append)

        state_ctx["pending_tool_calls"] = ()
        state_ctx["tool_executions"] = tool_executions
        save_state_coro = self._save_state_checkpoint(
            run_id=claimed.run_id,
            seq=seq,
            created_at=claimed.created_at,
            status="running",
            iteration=claimed.iteration,
            messages=history,
            turn_messages=turn_messages,
            pending_tool_calls=(),
            completed_tool_results=tuple(
                (tc.id, completed_map[tc.id])
                for tc in ordered_calls
                if tc.id in completed_map
            ),
            tool_executions=tool_executions,
        )
        if run_deadline is not None:
            await self._await_with_run_deadline(save_state_coro, run_deadline)
        else:
            await save_state_coro
        return tool_executions, None, None

    async def _resume_run_loop(
        self,
        run_id: str,
        *,
        recover_abandoned: bool = False,
        **kwargs: Any,
    ) -> AgentResult:
        async with self._acquire_run_lock(run_id):
            claimed, seq = await self._claim_resumable_state(
                run_id, recover_abandoned=recover_abandoned
            )
            history = list(claimed.messages)
            turn_messages = list(claimed.turn_messages)
            base_len = max(0, len(history) - len(turn_messages))
            fallback_base = list(history[:base_len])
            fallback_added = list(turn_messages)
            state_ctx: dict[str, Any] = {
                "history": history,
                "turn_messages": turn_messages,
                "pending_tool_calls": claimed.pending_tool_calls,
                "tool_executions": claimed.tool_executions,
                "awaiting_approval": False,
            }
            if claimed.pending_tool_calls or claimed.completed_tool_results:
                progress = [claimed.iteration]
            else:
                progress = [max(0, claimed.iteration - 1)]

            await _aemit_event(
                AgentStartEvent(
                    run_id=run_id,
                    model=self.model.model_name,
                    max_iterations=self.max_iterations,
                )
            )
            status: ExecutionStatus = "failed"
            try:
                tool_executions, pending_state, pending_approval = (
                    await self._resolve_resumed_tools(
                        claimed,
                        seq=seq,
                        history=history,
                        turn_messages=turn_messages,
                        fallback_base=fallback_base,
                        fallback_added=fallback_added,
                        tool_executions=claimed.tool_executions,
                        state_ctx=state_ctx,
                        model_kwargs=self._build_model_kwargs(kwargs),
                    )
                )
                if pending_approval is not None and pending_state is not None:
                    await self._save_state_checkpoint(
                        run_id=run_id,
                        seq=seq,
                        created_at=claimed.created_at,
                        status="awaiting_approval",
                        iteration=claimed.iteration,
                        messages=history,
                        turn_messages=turn_messages,
                        pending_tool_calls=state_ctx["pending_tool_calls"],
                        completed_tool_results=(),
                        tool_executions=tool_executions,
                    )
                    status = "completed"
                    last_assistant = next(
                        (m for m in reversed(history) if m.role == "assistant"),
                        Message(role="assistant", content=""),
                    )
                    return AgentResult(
                        response=ModelResponse(message=last_assistant),
                        messages=tuple(history),
                        iterations=claimed.iteration,
                        max_iterations_reached=False,
                        termination_reason="awaiting_approval",
                        tool_executions=tool_executions,
                        pending_approval=pending_approval,
                        pending_state=pending_state,
                    )

                last_response = (
                    ModelResponse(message=history[-1])
                    if history and history[-1].role == "assistant"
                    else None
                )
                result = await self._run_turns(
                    run_id=run_id,
                    history=history,
                    fallback_base=fallback_base,
                    fallback_added=fallback_added,
                    turn_messages=turn_messages,
                    progress=progress,
                    tool_executions=tool_executions,
                    last_response=last_response,
                    kwargs=kwargs,
                    seq=seq,
                    created_at=claimed.created_at,
                    state_ctx=state_ctx,
                )
                terminal_status: CheckpointStatus = (
                    "awaiting_approval" if state_ctx["awaiting_approval"] else "completed"
                )
                await self._save_state_checkpoint(
                    run_id=run_id,
                    seq=seq,
                    created_at=claimed.created_at,
                    status=terminal_status,
                    iteration=result.iterations,
                    messages=result.messages,
                    turn_messages=turn_messages,
                    pending_tool_calls=(
                        state_ctx["pending_tool_calls"]
                        if terminal_status == "awaiting_approval"
                        else ()
                    ),
                    completed_tool_results=(),
                    tool_executions=result.tool_executions,
                )
                status = "completed"
                return result
            except asyncio.CancelledError:
                status = "cancelled"
                try:
                    await asyncio.shield(
                        self._save_state_checkpoint(
                            run_id=run_id,
                            seq=seq,
                            created_at=claimed.created_at,
                            status="cancelled",
                            iteration=progress[0],
                            messages=state_ctx["history"],
                            turn_messages=state_ctx["turn_messages"],
                            pending_tool_calls=state_ctx["pending_tool_calls"],
                            completed_tool_results=(),
                            tool_executions=state_ctx["tool_executions"],
                        )
                    )
                except Exception:
                    pass
                raise
            except Exception:
                status = "failed"
                try:
                    await self._save_state_checkpoint(
                        run_id=run_id,
                        seq=seq,
                        created_at=claimed.created_at,
                        status="failed",
                        iteration=progress[0],
                        messages=state_ctx["history"],
                        turn_messages=state_ctx["turn_messages"],
                        pending_tool_calls=state_ctx["pending_tool_calls"],
                        completed_tool_results=(),
                        tool_executions=state_ctx["tool_executions"],
                    )
                except Exception:
                    pass
                raise
            finally:
                await _aemit_event(
                    AgentEndEvent(run_id=run_id, iterations=progress[0], status=status)
                )

    async def resume_run(
        self,
        run_id: str,
        *,
        callbacks: Sequence[CallbackLike] | None = None,
        recover_abandoned: bool = False,
        **kwargs: Any,
    ) -> AgentResult:
        """Resume an interrupted AgentState checkpoint by run_id."""
        scoped = self._scoped_callbacks(callbacks)
        run_deadline = self._resolve_run_deadline()
        if run_deadline is None:
            token = _callback_handlers.set(scoped)
            try:
                return await self._resume_run_loop(
                    run_id, recover_abandoned=recover_abandoned, **kwargs
                )
            finally:
                _callback_handlers.reset(token)

        remaining = run_deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise AgentTimeoutError("Agent execution deadline already exceeded.")
        token = _callback_handlers.set(scoped)
        try:
            return await asyncio.wait_for(
                self._resume_run_loop(
                    run_id, recover_abandoned=recover_abandoned, **kwargs
                ),
                timeout=remaining,
            )
        except asyncio.TimeoutError:
            raise AgentTimeoutError(
                "Agent execution timed out before completion."
            ) from None
        finally:
            _callback_handlers.reset(token)

    async def astream_resume_run(
        self,
        run_id: str,
        *,
        callbacks: Sequence[CallbackLike] | None = None,
        recover_abandoned: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Resume an interrupted AgentState checkpoint by run_id and stream remaining turns."""
        loop = asyncio.get_running_loop()
        run_deadline = self._resolve_run_deadline()
        token = _callback_handlers.set(self._scoped_callbacks(callbacks))
        try:
            async with self._acquire_run_lock(run_id):
                claimed, seq = await self._claim_resumable_state(
                    run_id, recover_abandoned=recover_abandoned
                )
                history = list(claimed.messages)
                turn_messages = list(claimed.turn_messages)
                base_len = max(0, len(history) - len(turn_messages))
                fallback_base = list(history[:base_len])
                fallback_added = list(turn_messages)
                state_ctx: dict[str, Any] = {
                    "history": history,
                    "turn_messages": turn_messages,
                    "pending_tool_calls": claimed.pending_tool_calls,
                    "tool_executions": claimed.tool_executions,
                    "awaiting_approval": False,
                }
                if claimed.pending_tool_calls or claimed.completed_tool_results:
                    progress = [claimed.iteration]
                else:
                    progress = [max(0, claimed.iteration - 1)]

                await _aemit_event(
                    AgentStartEvent(
                        run_id=run_id,
                        model=self.model.model_name,
                        max_iterations=self.max_iterations,
                    )
                )
                status: ExecutionStatus = "failed"
                try:
                    tool_executions, pending_state, pending_approval = (
                        await self._resolve_resumed_tools(
                            claimed,
                            seq=seq,
                            history=history,
                            turn_messages=turn_messages,
                            fallback_base=fallback_base,
                            fallback_added=fallback_added,
                            tool_executions=claimed.tool_executions,
                            state_ctx=state_ctx,
                            model_kwargs=self._build_model_kwargs(kwargs),
                            run_deadline=run_deadline,
                        )
                    )
                    if pending_approval is not None and pending_state is not None:
                        await self._await_with_run_deadline(
                            self._save_state_checkpoint(
                                run_id=run_id,
                                seq=seq,
                                created_at=claimed.created_at,
                                status="awaiting_approval",
                                iteration=claimed.iteration,
                                messages=history,
                                turn_messages=turn_messages,
                                pending_tool_calls=state_ctx["pending_tool_calls"],
                                completed_tool_results=(),
                                tool_executions=tool_executions,
                            ),
                            run_deadline,
                        )
                        yield StreamChunk(
                            delta="",
                            finish_reason="awaiting_approval",
                            approval_request=pending_approval,
                            pending_state=pending_state,
                        )
                        status = "completed"
                        return

                    inner = self._stream_turns(
                        run_id=run_id,
                        loop=loop,
                        run_deadline=run_deadline,
                        history=history,
                        fallback_base=fallback_base,
                        fallback_added=fallback_added,
                        turn_messages=turn_messages,
                        progress=progress,
                        tool_executions=tool_executions,
                        kwargs=kwargs,
                        seq=seq,
                        created_at=claimed.created_at,
                        state_ctx=state_ctx,
                    )
                    try:
                        async for chunk in inner:
                            yield chunk
                    finally:
                        await inner.aclose()

                    terminal_status: CheckpointStatus = (
                        "awaiting_approval"
                        if state_ctx["awaiting_approval"]
                        else "completed"
                    )
                    await self._await_with_run_deadline(
                        self._save_state_checkpoint(
                            run_id=run_id,
                            seq=seq,
                            created_at=claimed.created_at,
                            status=terminal_status,
                            iteration=progress[0],
                            messages=history,
                            turn_messages=turn_messages,
                            pending_tool_calls=(
                                state_ctx["pending_tool_calls"]
                                if terminal_status == "awaiting_approval"
                                else ()
                            ),
                            completed_tool_results=(),
                            tool_executions=state_ctx["tool_executions"],
                        ),
                        run_deadline,
                    )
                    status = "completed"
                except (asyncio.CancelledError, GeneratorExit):
                    status = "cancelled"
                    try:
                        await asyncio.shield(
                            self._save_state_checkpoint(
                                run_id=run_id,
                                seq=seq,
                                created_at=claimed.created_at,
                                status="cancelled",
                                iteration=progress[0],
                                messages=state_ctx["history"],
                                turn_messages=state_ctx["turn_messages"],
                                pending_tool_calls=state_ctx["pending_tool_calls"],
                                completed_tool_results=(),
                                tool_executions=state_ctx["tool_executions"],
                            )
                        )
                    except Exception:
                        pass
                    raise
                except Exception:
                    status = "failed"
                    try:
                        await self._save_state_checkpoint(
                            run_id=run_id,
                            seq=seq,
                            created_at=claimed.created_at,
                            status="failed",
                            iteration=progress[0],
                            messages=state_ctx["history"],
                            turn_messages=state_ctx["turn_messages"],
                            pending_tool_calls=state_ctx["pending_tool_calls"],
                            completed_tool_results=(),
                            tool_executions=state_ctx["tool_executions"],
                        )
                    except Exception:
                        pass
                    raise
                finally:
                    await _aemit_event(
                        AgentEndEvent(
                            run_id=run_id, iterations=progress[0], status=status
                        )
                    )
        finally:
            _callback_handlers.reset(token)

    async def _save_checkpoint(
        self,
        pending: PendingExecution,
        *,
        status: CheckpointStatus = "awaiting_approval",
        resolved_decisions: dict[str, ApprovalResponse] | None = None,
        created_at: str | None = None,
    ) -> InterruptedRunState | None:
        if self.checkpoint_store is None:
            return None
        now = _utc_now_iso()
        checkpoint = InterruptedRunState(
            pause_id=pending.pause_id,
            run_id=pending.run_id,
            status=status,
            iteration=pending.iteration,
            messages=pending.messages,
            turn_messages=pending.turn_messages,
            fallback_base=pending.fallback_base,
            fallback_added=pending.fallback_added,
            pending_calls=pending.approval_request.pending_calls if status == "awaiting_approval" else (),
            completed_tool_results=dict(pending.resolved_results),
            resolved_decisions=dict(resolved_decisions or {}),
            tool_executions=pending.tool_executions,
            max_iterations=self.max_iterations,
            max_tool_executions=self.max_tool_executions,
            tool_schema_hashes=build_tool_schema_hashes(
                pending.approval_request.pending_calls, self.tools
            ),
            created_at=created_at or now,
            updated_at=now,
        )
        await self.checkpoint_store.save(checkpoint)
        return checkpoint

    async def _update_terminal_checkpoint(
        self,
        checkpoint: InterruptedRunState,
        target_status: CheckpointStatus,
        *,
        messages: tuple[Message, ...] | None = None,
        turn_messages: tuple[Message, ...] | None = None,
        tool_executions: int | None = None,
    ) -> None:
        if self.checkpoint_store is None:
            return
        validate_checkpoint_transition(checkpoint.status, target_status)
        updated = InterruptedRunState(
            checkpoint_version=checkpoint.checkpoint_version,
            pause_id=checkpoint.pause_id,
            run_id=checkpoint.run_id,
            status=target_status,
            iteration=checkpoint.iteration,
            messages=messages if messages is not None else checkpoint.messages,
            turn_messages=turn_messages if turn_messages is not None else checkpoint.turn_messages,
            fallback_base=checkpoint.fallback_base,
            fallback_added=checkpoint.fallback_added,
            pending_calls=(),
            completed_tool_results=checkpoint.completed_tool_results,
            resolved_decisions=checkpoint.resolved_decisions,
            tool_executions=tool_executions if tool_executions is not None else checkpoint.tool_executions,
            max_iterations=checkpoint.max_iterations,
            max_tool_executions=checkpoint.max_tool_executions,
            tool_schema_hashes=checkpoint.tool_schema_hashes,
            created_at=checkpoint.created_at,
            updated_at=_utc_now_iso(),
        )
        await self.checkpoint_store.save(updated)

    async def _load_and_claim_checkpoint(
        self,
        run_id: str,
        decisions: Sequence[ApprovalResponse],
    ) -> tuple[InterruptedRunState, PendingExecution]:
        if self.checkpoint_store is None:
            raise CheckpointError("Agent has no configured checkpoint_store.")
        checkpoint = await self.checkpoint_store.load(run_id)
        if checkpoint is None:
            raise CheckpointError(f"No checkpoint found for run_id={run_id!r}.")
        validate_checkpoint_transition(checkpoint.status, "resuming")
        verify_checkpoint_tools(checkpoint, self.tools)

        req = ApprovalRequest(
            run_id=checkpoint.run_id,
            iteration=checkpoint.iteration,
            pending_calls=checkpoint.pending_calls,
        )
        pending = PendingExecution(
            pause_id=checkpoint.pause_id,
            run_id=checkpoint.run_id,
            iteration=checkpoint.iteration,
            messages=checkpoint.messages,
            turn_messages=checkpoint.turn_messages,
            fallback_base=checkpoint.fallback_base,
            fallback_added=checkpoint.fallback_added,
            tool_executions=checkpoint.tool_executions,
            approval_request=req,
            resolved_results=dict(checkpoint.completed_tool_results),
        )
        # Validate decisions before claiming 'resuming' so invalid input leaves checkpoint recoverable.
        self._validate_pending_decisions(pending, decisions)

        claiming = InterruptedRunState(
            checkpoint_version=checkpoint.checkpoint_version,
            pause_id=checkpoint.pause_id,
            run_id=checkpoint.run_id,
            status="resuming",
            iteration=checkpoint.iteration,
            messages=checkpoint.messages,
            turn_messages=checkpoint.turn_messages,
            fallback_base=checkpoint.fallback_base,
            fallback_added=checkpoint.fallback_added,
            pending_calls=checkpoint.pending_calls,
            completed_tool_results=checkpoint.completed_tool_results,
            resolved_decisions=checkpoint.resolved_decisions,
            tool_executions=checkpoint.tool_executions,
            max_iterations=checkpoint.max_iterations,
            max_tool_executions=checkpoint.max_tool_executions,
            tool_schema_hashes=checkpoint.tool_schema_hashes,
            created_at=checkpoint.created_at,
            updated_at=_utc_now_iso(),
        )
        await self.checkpoint_store.save(claiming)
        return claiming, pending

    async def resume_from_checkpoint(
        self,
        run_id: str,
        decisions: Sequence[ApprovalResponse],
        *,
        callbacks: Sequence[CallbackLike] | None = None,
    ) -> AgentResult:
        """Load a durable checkpoint by run_id, validate tools, and resume execution."""
        async with self._acquire_run_lock(run_id):
            claiming, pending = await self._load_and_claim_checkpoint(run_id, decisions)
            try:
                result = await self.resume(pending, decisions, callbacks=callbacks)
            except asyncio.CancelledError:
                await self._update_terminal_checkpoint(claiming, "cancelled")
                raise
            except Exception:
                await self._update_terminal_checkpoint(claiming, "failed")
                raise

            if result.termination_reason == "cancelled":
                await self._update_terminal_checkpoint(
                    claiming,
                    "cancelled",
                    tool_executions=result.tool_executions,
                )
            elif result.termination_reason == "awaiting_approval" and result.pending_state is not None:
                merged_decisions = {
                    **claiming.resolved_decisions,
                    **{d.tool_call_id: d for d in decisions},
                }
                await self._save_checkpoint(
                    result.pending_state,
                    status="awaiting_approval",
                    resolved_decisions=merged_decisions,
                    created_at=claiming.created_at,
                )
            else:
                await self._update_terminal_checkpoint(
                    claiming,
                    "completed",
                    messages=result.messages,
                    tool_executions=result.tool_executions,
                )
            return result

    async def astream_resume_from_checkpoint(
        self,
        run_id: str,
        decisions: Sequence[ApprovalResponse],
        *,
        callbacks: Sequence[CallbackLike] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Load a durable checkpoint by run_id and stream resumed execution."""
        async with self._acquire_run_lock(run_id):
            claiming, pending = await self._load_and_claim_checkpoint(run_id, decisions)
            last_chunk: StreamChunk | None = None
            stream_state: dict[str, Any] = {}
            try:
                async for chunk in self._astream_resume_with_state(
                    pending,
                    decisions,
                    callbacks=callbacks,
                    final_state=stream_state,
                ):
                    last_chunk = chunk
                    yield chunk
            except (asyncio.CancelledError, GeneratorExit):
                await self._update_terminal_checkpoint(claiming, "cancelled")
                raise
            except Exception:
                await self._update_terminal_checkpoint(claiming, "failed")
                raise

            if last_chunk is not None and last_chunk.finish_reason == "cancelled":
                await self._update_terminal_checkpoint(
                    claiming,
                    "cancelled",
                    tool_executions=stream_state.get("tool_executions"),
                )
            elif (
                last_chunk is not None
                and last_chunk.finish_reason == "awaiting_approval"
                and last_chunk.pending_state is not None
            ):
                merged_decisions = {
                    **claiming.resolved_decisions,
                    **{d.tool_call_id: d for d in decisions},
                }
                await self._save_checkpoint(
                    last_chunk.pending_state,
                    status="awaiting_approval",
                    resolved_decisions=merged_decisions,
                    created_at=claiming.created_at,
                )
            else:
                await self._update_terminal_checkpoint(
                    claiming,
                    "completed",
                    messages=stream_state.get("messages"),
                    tool_executions=stream_state.get("tool_executions"),
                )

    async def resume(
        self,
        state: AgentResult | PendingExecution,
        decisions: Sequence[ApprovalResponse],
        *,
        callbacks: Sequence[CallbackLike] | None = None,
    ) -> AgentResult:
        """Resume a paused Agent execution with human approval decisions."""
        pending = self._extract_pending_execution(state)
        scoped = self._scoped_callbacks(callbacks)
        token = _callback_handlers.set(scoped)
        status: ExecutionStatus = "failed"
        progress = [pending.iteration]
        try:
            (
                outcome,
                next_req,
                next_state,
                ordered_msgs,
                new_tool_executions,
            ) = await self._resolve_pending_execution(pending, decisions)

            last_response = ModelResponse(message=pending.messages[-1])
            if outcome == "cancelled":
                status = "cancelled"
                return AgentResult(
                    response=last_response,
                    messages=pending.messages,
                    iterations=pending.iteration,
                    max_iterations_reached=False,
                    termination_reason="cancelled",
                    tool_executions=new_tool_executions,
                )
            if outcome == "partial":
                status = "completed"
                return AgentResult(
                    response=last_response,
                    messages=pending.messages,
                    iterations=pending.iteration,
                    max_iterations_reached=False,
                    termination_reason="awaiting_approval",
                    tool_executions=new_tool_executions,
                    pending_approval=next_req,
                    pending_state=next_state,
                )

            assert ordered_msgs is not None
            history = [*pending.messages, *ordered_msgs]
            turn_messages = [*pending.turn_messages, *ordered_msgs]
            fallback_added = [*pending.fallback_added, *ordered_msgs]
            result = await self._run_turns(
                run_id=pending.run_id,
                history=history,
                fallback_base=list(pending.fallback_base),
                fallback_added=fallback_added,
                turn_messages=turn_messages,
                progress=progress,
                tool_executions=new_tool_executions,
                last_response=last_response,
                kwargs=dict(pending.model_kwargs),
            )
            status = "completed"
            return result
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            try:
                await _aemit_event(
                    AgentEndEvent(run_id=pending.run_id, iterations=progress[0], status=status)
                )
            finally:
                _callback_handlers.reset(token)

    def _deadline_timeout_message(self) -> str:
        if self.run_timeout is not None and self.deadline is None:
            return f"Agent execution timed out after {self.run_timeout}s."
        return "Agent execution deadline exceeded."

    async def _await_with_run_deadline(
        self,
        coro: Awaitable[Any],
        run_deadline: float | None,
    ) -> Any:
        if run_deadline is None:
            return await coro
        remaining = run_deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            if inspect.iscoroutine(coro):
                coro.close()
            raise AgentTimeoutError(self._deadline_timeout_message())
        try:
            return await asyncio.wait_for(coro, timeout=remaining)
        except asyncio.TimeoutError:
            raise AgentTimeoutError(self._deadline_timeout_message()) from None

    async def _stream_turns(
        self,
        *,
        run_id: str,
        loop: asyncio.AbstractEventLoop,
        run_deadline: float | None,
        history: list[Message],
        fallback_base: list[Message],
        fallback_added: list[Message],
        turn_messages: list[Message],
        progress: list[int],
        tool_executions: int,
        kwargs: dict[str, Any],
        final_state: dict[str, Any] | None = None,
        seq: list[int] | None = None,
        created_at: str | None = None,
        state_ctx: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        while progress[0] < self.max_iterations:
            progress[0] += 1
            iteration = progress[0]
            await _aemit_event(IterationEvent(run_id=run_id, iteration=iteration))
            tool_schemas = self.tools.get_schemas() if len(self.tools) > 0 else None
            request_history = self._prepare_context(
                history,
                tool_schemas,
                fallback_history=[*fallback_base, *fallback_added],
            )
            if seq is not None and created_at is not None:
                if state_ctx is not None:
                    state_ctx["pending_tool_calls"] = ()
                    state_ctx["tool_executions"] = tool_executions
                await self._await_with_run_deadline(
                    self._save_state_checkpoint(
                        run_id=run_id,
                        seq=seq,
                        created_at=created_at,
                        status="running",
                        iteration=iteration,
                        messages=history,
                        turn_messages=turn_messages,
                        pending_tool_calls=(),
                        completed_tool_results=(),
                        tool_executions=tool_executions,
                    ),
                    run_deadline,
                )

            text_parts: list[str] = []
            tc_accum: dict[int, dict[str, Any]] = {}
            last_usage: Usage | None = None

            model_deadline = (
                loop.time() + self.model_timeout if self.model_timeout is not None else None
            )
            await _aemit_event(
                ModelStartEvent(
                    run_id=run_id,
                    model=self.model.model_name,
                    iteration=iteration,
                    message_count=len(request_history),
                    stream=True,
                )
            )
            stream_kwargs = self._build_model_kwargs(kwargs)
            stream = self.model.astream(request_history, tools=tool_schemas, **stream_kwargs)
            try:
                while True:
                    run_rem = run_deadline - loop.time() if run_deadline is not None else None
                    if run_rem is not None and run_rem <= 0:
                        raise AgentTimeoutError(self._deadline_timeout_message())
                    model_rem = (
                        model_deadline - loop.time() if model_deadline is not None else None
                    )
                    if model_rem is not None and model_rem <= 0:
                        raise ModelTimeoutError(
                            f"Agent model stream timed out after {self.model_timeout}s."
                        )

                    if run_rem is not None and model_rem is not None:
                        step_timeout: float | None = min(run_rem, model_rem)
                        run_won = run_rem <= model_rem
                    elif run_rem is not None:
                        step_timeout = run_rem
                        run_won = True
                    elif model_rem is not None:
                        step_timeout = model_rem
                        run_won = False
                    else:
                        step_timeout = None
                        run_won = False

                    try:
                        if step_timeout is not None:
                            chunk = await asyncio.wait_for(
                                stream.__anext__(), timeout=step_timeout
                            )
                        else:
                            chunk = await stream.__anext__()
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError:
                        if run_won:
                            raise AgentTimeoutError(
                                self._deadline_timeout_message()
                            ) from None
                        raise ModelTimeoutError(
                            f"Agent model stream timed out after {self.model_timeout}s."
                        ) from None

                    if chunk.usage is not None:
                        last_usage = chunk.usage
                    if chunk.delta:
                        text_parts.append(chunk.delta)
                    if chunk.tool_calls:
                        for tc_delta in chunk.tool_calls:
                            entry = tc_accum.setdefault(
                                tc_delta.index, {"id": "", "name": "", "args": []}
                            )
                            if tc_delta.id:
                                entry["id"] += tc_delta.id
                            if tc_delta.name:
                                entry["name"] += tc_delta.name
                            if tc_delta.arguments_delta:
                                entry["args"].append(tc_delta.arguments_delta)
                    yield chunk
            finally:
                await stream.aclose()
            await _aemit_event(
                ModelEndEvent(
                    run_id=run_id,
                    model=self.model.model_name,
                    iteration=iteration,
                    stream=True,
                    usage=last_usage,
                )
            )

            tool_calls = self._reconstruct_tool_calls(tc_accum)
            assistant_msg = Message(
                role="assistant",
                content="".join(text_parts) or None,
                tool_calls=tool_calls,
            )
            history.append(assistant_msg)
            turn_messages.append(assistant_msg)
            fallback_added.append(assistant_msg)
            if not tool_calls:
                await self._await_with_run_deadline(
                    persist_memory_turn(self.memory, turn_messages), run_deadline
                )
                if final_state is not None:
                    final_state["messages"] = tuple(history)
                    final_state["tool_executions"] = tool_executions
                return

            if seq is not None and created_at is not None:
                if state_ctx is not None:
                    state_ctx["pending_tool_calls"] = tuple(tool_calls)
                await self._await_with_run_deadline(
                    self._save_state_checkpoint(
                        run_id=run_id,
                        seq=seq,
                        created_at=created_at,
                        status="running",
                        iteration=iteration,
                        messages=history,
                        turn_messages=turn_messages,
                        pending_tool_calls=tool_calls,
                        completed_tool_results=(),
                        tool_executions=tool_executions,
                    ),
                    run_deadline,
                )

            self._check_tool_execution_budget(tool_executions, tool_calls)
            pending_approval = await self._await_with_run_deadline(
                self._evaluate_approval(tool_calls, run_id=run_id, iteration=iteration),
                run_deadline,
            )
            if pending_approval is not None:
                pending_state = PendingExecution(
                    run_id=run_id,
                    iteration=iteration,
                    messages=tuple(history),
                    turn_messages=tuple(turn_messages),
                    fallback_base=tuple(fallback_base),
                    fallback_added=tuple(fallback_added),
                    tool_executions=tool_executions,
                    approval_request=pending_approval,
                    model_kwargs=stream_kwargs,
                )
                await self._await_with_run_deadline(
                    self._save_checkpoint(pending_state, status="awaiting_approval"),
                    run_deadline,
                )
                if state_ctx is not None:
                    state_ctx["awaiting_approval"] = True
                yield StreamChunk(
                    delta="",
                    finish_reason="awaiting_approval",
                    approval_request=pending_approval,
                    pending_state=pending_state,
                )
                return
            tool_msgs = await self._await_with_run_deadline(
                self._execute_tool_calls(tool_calls, iteration=iteration, run_id=run_id),
                run_deadline,
            )
            tool_executions += len(tool_msgs)
            history.extend(tool_msgs)
            turn_messages.extend(tool_msgs)
            fallback_added.extend(tool_msgs)
            if seq is not None and created_at is not None:
                if state_ctx is not None:
                    state_ctx["pending_tool_calls"] = ()
                    state_ctx["tool_executions"] = tool_executions
                await self._await_with_run_deadline(
                    self._save_state_checkpoint(
                        run_id=run_id,
                        seq=seq,
                        created_at=created_at,
                        status="running",
                        iteration=iteration,
                        messages=history,
                        turn_messages=turn_messages,
                        pending_tool_calls=(),
                        completed_tool_results=tuple(
                            (tc.id, msg)
                            for tc, msg in zip(tool_calls, tool_msgs, strict=True)
                        ),
                        tool_executions=tool_executions,
                    ),
                    run_deadline,
                )

        if self.raise_on_max_iterations:
            raise MaxIterationsError(self.max_iterations)
        await self._await_with_run_deadline(
            persist_memory_turn(self.memory, turn_messages), run_deadline
        )
        if final_state is not None:
            final_state["messages"] = tuple(history)
            final_state["tool_executions"] = tool_executions

    async def astream(
        self,
        input_or_messages: str | Sequence[Message],
        *,
        callbacks: Sequence[CallbackLike] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream model chunks across tool-calling turns until completion or termination limit."""
        loop = asyncio.get_running_loop()
        run_deadline = self._resolve_run_deadline()
        run_id = uuid.uuid4().hex
        created_at = _utc_now_iso()
        seq = [0]
        state_ctx: dict[str, Any] = {
            "history": [],
            "turn_messages": [],
            "pending_tool_calls": (),
            "tool_executions": 0,
            "awaiting_approval": False,
        }
        token = _callback_handlers.set(self._scoped_callbacks(callbacks))

        progress = [0]
        status: ExecutionStatus = "failed"
        parent_ctx = _get_delegation_context()
        loop = asyncio.get_running_loop()
        own_deadline = self._resolve_run_deadline()
        policy_deadline = (
            loop.time() + self.delegation_policy.run_timeout
            if self.delegation_policy is not None
            and self.delegation_policy.run_timeout is not None
            else None
        )
        if parent_ctx is None:
            eff_policy = self.delegation_policy
            eff_deadline = _merge_deadlines(own_deadline, policy_deadline)
            eff_budget = (
                _DelegationBudget(max_tasks=eff_policy.max_delegated_tasks)
                if eff_policy is not None
                else None
            )
            child_ctx = _DelegationContext(
                depth=0,
                ancestry=frozenset({id(self)}),
                policy=eff_policy,
                budget=eff_budget,
                deadline=eff_deadline,
                parent_run_id=run_id,
            )
        else:
            eff_policy = _merge_policies(parent_ctx.policy, self.delegation_policy)
            eff_deadline = _merge_deadlines(
                parent_ctx.deadline,
                _merge_deadlines(own_deadline, policy_deadline),
            )
            eff_budget = parent_ctx.budget
            if eff_budget is None and eff_policy is not None:
                eff_budget = _DelegationBudget(max_tasks=eff_policy.max_delegated_tasks)
            child_ctx = _DelegationContext(
                depth=parent_ctx.depth,
                ancestry=parent_ctx.ancestry | {id(self)},
                policy=eff_policy,
                budget=eff_budget,
                deadline=eff_deadline,
                parent_run_id=run_id,
            )
        ctx_token = _delegation_context.set(child_ctx)
        try:
            await _aemit_event(
                AgentStartEvent(
                    run_id=run_id,
                    model=self.model.model_name,
                    max_iterations=self.max_iterations,
                )
            )
            history, fallback_base, turn_messages = await self._await_with_run_deadline(
                self._init_run_history(input_or_messages), run_deadline
            )
            state_ctx["history"] = history
            state_ctx["turn_messages"] = turn_messages
            inner = self._stream_turns(
                run_id=run_id,
                loop=loop,
                run_deadline=run_deadline,
                history=history,
                fallback_base=fallback_base,
                fallback_added=[],
                turn_messages=turn_messages,
                progress=progress,
                tool_executions=0,
                kwargs=kwargs,
                seq=seq,
                created_at=created_at,
                state_ctx=state_ctx,
            )
            try:
                async for chunk in inner:
                    yield chunk
            finally:
                await inner.aclose()
            terminal_status: CheckpointStatus = (
                "awaiting_approval" if state_ctx["awaiting_approval"] else "completed"
            )
            await self._await_with_run_deadline(
                self._save_state_checkpoint(
                    run_id=run_id,
                    seq=seq,
                    created_at=created_at,
                    status=terminal_status,
                    iteration=progress[0],
                    messages=history,
                    turn_messages=turn_messages,
                    pending_tool_calls=(
                        state_ctx["pending_tool_calls"]
                        if terminal_status == "awaiting_approval"
                        else ()
                    ),
                    completed_tool_results=(),
                    tool_executions=state_ctx["tool_executions"],
                ),
                run_deadline,
            )
            status = "completed"
        except (asyncio.CancelledError, GeneratorExit):
            status = "cancelled"
            try:
                await asyncio.shield(
                    self._save_state_checkpoint(
                        run_id=run_id,
                        seq=seq,
                        created_at=created_at,
                        status="cancelled",
                        iteration=progress[0],
                        messages=state_ctx["history"],
                        turn_messages=state_ctx["turn_messages"],
                        pending_tool_calls=state_ctx["pending_tool_calls"],
                        completed_tool_results=(),
                        tool_executions=state_ctx["tool_executions"],
                    )
                )
            except Exception:
                pass
            raise
        except Exception:
            status = "failed"
            try:
                await self._save_state_checkpoint(
                    run_id=run_id,
                    seq=seq,
                    created_at=created_at,
                    status="failed",
                    iteration=progress[0],
                    messages=state_ctx["history"],
                    turn_messages=state_ctx["turn_messages"],
                    pending_tool_calls=state_ctx["pending_tool_calls"],
                    completed_tool_results=(),
                    tool_executions=state_ctx["tool_executions"],
                )
            except Exception:
                pass
            raise
        finally:
            try:
                await _aemit_event(
                    AgentEndEvent(run_id=run_id, iterations=progress[0], status=status)
                )
            finally:
                _delegation_context.reset(ctx_token)
                _callback_handlers.reset(token)

    async def astream_resume(
        self,
        state: AgentResult | PendingExecution,
        decisions: Sequence[ApprovalResponse],
        *,
        callbacks: Sequence[CallbackLike] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Resume a paused streaming Agent execution with human approval decisions."""
        async for chunk in self._astream_resume_with_state(
            state, decisions, callbacks=callbacks
        ):
            yield chunk

    async def _astream_resume_with_state(
        self,
        state: AgentResult | PendingExecution,
        decisions: Sequence[ApprovalResponse],
        *,
        callbacks: Sequence[CallbackLike] | None = None,
        final_state: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        pending = self._extract_pending_execution(state)
        loop = asyncio.get_running_loop()
        run_deadline = self._resolve_run_deadline()
        token = _callback_handlers.set(self._scoped_callbacks(callbacks))
        progress = [pending.iteration]
        status: ExecutionStatus = "failed"
        try:
            (
                outcome,
                next_req,
                next_state,
                ordered_msgs,
                new_tool_executions,
            ) = await self._await_with_run_deadline(
                self._resolve_pending_execution(pending, decisions),
                run_deadline,
            )
            if outcome == "cancelled":
                if final_state is not None:
                    final_state["tool_executions"] = new_tool_executions
                yield StreamChunk(delta="", finish_reason="cancelled")
                status = "cancelled"
                return
            if outcome == "partial":
                yield StreamChunk(
                    delta="",
                    finish_reason="awaiting_approval",
                    approval_request=next_req,
                    pending_state=next_state,
                )
                status = "completed"
                return

            assert ordered_msgs is not None
            inner = self._stream_turns(
                run_id=pending.run_id,
                loop=loop,
                run_deadline=run_deadline,
                history=[*pending.messages, *ordered_msgs],
                fallback_base=list(pending.fallback_base),
                fallback_added=[*pending.fallback_added, *ordered_msgs],
                turn_messages=[*pending.turn_messages, *ordered_msgs],
                progress=progress,
                tool_executions=new_tool_executions,
                kwargs=dict(pending.model_kwargs),
                final_state=final_state,
            )
            try:
                async for chunk in inner:
                    yield chunk
            finally:
                await inner.aclose()
            status = "completed"
        except (asyncio.CancelledError, GeneratorExit):
            status = "cancelled"
            raise
        finally:
            try:
                await _aemit_event(
                    AgentEndEvent(run_id=pending.run_id, iterations=progress[0], status=status)
                )
            finally:
                _callback_handlers.reset(token)


async def run_agent(
    model: Model,
    input_or_messages: str | Sequence[Message],
    tools: ToolRegistry | Sequence[Tool | Callable[..., Any]] | None = None,
    system_prompt: str | None = None,
    max_iterations: int = 10,
    max_tool_concurrency: int | None = None,
    max_context_tokens: int | None = None,
    reserve_output_tokens: int = 0,
    token_counter: TokenCounter | None = None,
    memory: Any | None = None,
    model_timeout: float | None = None,
    tool_timeout: float | None = None,
    run_timeout: float | None = None,
    max_tool_executions: int | None = None,
    deadline: float | None = None,
    raise_on_max_iterations: bool = False,
    callbacks: Sequence[CallbackLike] | None = None,
    output_config: OutputConfig | None = None,
    output_type: type[BaseModel] | None = None,
    parser: OutputParser[Any] | None = None,
    approval_policy: ApprovalPolicy | None = None,
    checkpoint_store: CheckpointStore | None = None,
    **kwargs: Any,
) -> AgentResult:
    """Convenience helper to run an agent loop in a single asynchronous call."""
    agent = Agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        max_iterations=max_iterations,
        max_tool_concurrency=max_tool_concurrency,
        max_context_tokens=max_context_tokens,
        reserve_output_tokens=reserve_output_tokens,
        token_counter=token_counter,
        memory=memory,
        model_timeout=model_timeout,
        tool_timeout=tool_timeout,
        run_timeout=run_timeout,
        max_tool_executions=max_tool_executions,
        deadline=deadline,
        raise_on_max_iterations=raise_on_max_iterations,
        callbacks=callbacks,
        output_config=output_config,
        output_type=output_type,
        parser=parser,
        approval_policy=approval_policy,
        checkpoint_store=checkpoint_store,
    )
    return await agent.run(input_or_messages, **kwargs)
