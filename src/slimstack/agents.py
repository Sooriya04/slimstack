"""Lightweight agent execution loop for SlimStack."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Sequence
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict

from slimstack._http import _validate_timeout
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
    PendingToolCall,
)
from slimstack.models import Model, ModelTimeoutError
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
        self.approval_policy = approval_policy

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
        extra = _resolve_callbacks(callbacks)
        return (*self.callbacks, *extra) if extra else self.callbacks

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

    async def _run_loop(
        self,
        input_or_messages: str | Sequence[Message],
        **kwargs: Any,
    ) -> AgentResult:
        run_id = uuid.uuid4().hex
        await _aemit_event(
            AgentStartEvent(
                run_id=run_id,
                model=self.model.model_name,
                max_iterations=self.max_iterations,
            )
        )
        iteration = 0
        status: ExecutionStatus = "failed"
        try:
            history, fallback_base, turn_messages = await self._init_run_history(
                input_or_messages
            )
            fallback_added: list[Message] = []

            tool_executions = 0
            last_response: ModelResponse | None = None

            while iteration < self.max_iterations:
                iteration += 1
                await _aemit_event(IterationEvent(run_id=run_id, iteration=iteration))
                tool_schemas = self.tools.get_schemas() if len(self.tools) > 0 else None
                request_history = self._prepare_context(
                    history,
                    tool_schemas,
                    fallback_history=[*fallback_base, *fallback_added],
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

                # If model returned no tool calls, generation is complete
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
                    status = "completed"
                    return AgentResult(
                        response=last_response,
                        messages=tuple(history),
                        iterations=iteration,
                        max_iterations_reached=False,
                        termination_reason="completed",
                        tool_executions=tool_executions,
                        parsed_output=parsed_output,
                        output_corrections=output_corrections,
                    )

                self._check_tool_execution_budget(
                    tool_executions, last_response.message.tool_calls
                )
                pending_approval = await self._evaluate_approval(
                    last_response.message.tool_calls,
                    run_id=run_id,
                    iteration=iteration,
                )
                if pending_approval is not None:
                    status = "completed"
                    return AgentResult(
                        response=last_response,
                        messages=tuple(history),
                        iterations=iteration,
                        max_iterations_reached=False,
                        termination_reason="awaiting_approval",
                        tool_executions=tool_executions,
                        pending_approval=pending_approval,
                    )
                # Execute all requested tool calls concurrently, preserving order
                tool_msgs = await self._execute_tool_calls(
                    last_response.message.tool_calls,
                    iteration=iteration,
                    run_id=run_id,
                )
                tool_executions += len(tool_msgs)
                history.extend(tool_msgs)
                turn_messages.extend(tool_msgs)
                fallback_added.extend(tool_msgs)

            # Iteration limit reached without terminal text response
            assert last_response is not None
            if self.raise_on_max_iterations:
                raise MaxIterationsError(self.max_iterations)
            await persist_memory_turn(self.memory, turn_messages)
            status = "completed"
            return AgentResult(
                response=last_response,
                messages=tuple(history),
                iterations=iteration,
                max_iterations_reached=True,
                termination_reason="max_iterations",
                tool_executions=tool_executions,
            )
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            await _aemit_event(
                AgentEndEvent(run_id=run_id, iterations=iteration, status=status)
            )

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
        token = _callback_handlers.set(self._scoped_callbacks(callbacks))

        iteration = 0
        status: ExecutionStatus = "failed"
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
            fallback_added: list[Message] = []
            tool_executions = 0

            while iteration < self.max_iterations:
                iteration += 1
                await _aemit_event(IterationEvent(run_id=run_id, iteration=iteration))
                tool_schemas = self.tools.get_schemas() if len(self.tools) > 0 else None
                request_history = self._prepare_context(
                    history,
                    tool_schemas,
                    fallback_history=[*fallback_base, *fallback_added],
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
                    status = "completed"
                    return

                self._check_tool_execution_budget(tool_executions, tool_calls)
                pending_approval = await self._await_with_run_deadline(
                    self._evaluate_approval(tool_calls, run_id=run_id, iteration=iteration),
                    run_deadline,
                )
                if pending_approval is not None:
                    yield StreamChunk(
                        delta="",
                        finish_reason="awaiting_approval",
                        approval_request=pending_approval,
                    )
                    status = "completed"
                    return
                tool_msgs = await self._await_with_run_deadline(
                    self._execute_tool_calls(tool_calls, iteration=iteration, run_id=run_id),
                    run_deadline,
                )
                tool_executions += len(tool_msgs)
                history.extend(tool_msgs)
                turn_messages.extend(tool_msgs)
                fallback_added.extend(tool_msgs)

            if self.raise_on_max_iterations:
                raise MaxIterationsError(self.max_iterations)
            await self._await_with_run_deadline(
                persist_memory_turn(self.memory, turn_messages), run_deadline
            )
            status = "completed"
        except (asyncio.CancelledError, GeneratorExit):
            status = "cancelled"
            raise
        finally:
            try:
                await _aemit_event(
                    AgentEndEvent(run_id=run_id, iterations=iteration, status=status)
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
    )
    return await agent.run(input_or_messages, **kwargs)
