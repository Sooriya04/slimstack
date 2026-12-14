"""Internal checkpoint and HITL resume mixin for SlimStack Agent."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import TYPE_CHECKING, Any

from slimstack.checkpoints import (
    CHECKPOINT_VERSION,
    AgentState,
    CheckpointError,
    CheckpointStatus,
    InterruptedRunState,
    RunRecoveryInfo,
    _utc_now_iso,
    assess_run_recovery,
    build_tool_schema_hashes,
    validate_checkpoint_transition,
    verify_checkpoint_tools,
)
from slimstack.events import (
    AgentEndEvent,
    AgentStartEvent,
    CallbackLike,
    ExecutionStatus,
    _aemit_event,
    _callback_handlers,
)
from slimstack.hitl import (
    ApprovalRequest,
    ApprovalResponse,
    PendingExecution,
)
from slimstack.types.engine import ModelResponse, StreamChunk
from slimstack.types.messages import Message

if TYPE_CHECKING:
    from slimstack.agents import AgentResult


class _AgentResumeMixin:
    """Mixin providing checkpoint inspection, AgentState resume, and HITL resume."""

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
                    return _agent_types()[0](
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
            raise _agent_types()[1]("Agent execution deadline already exceeded.")
        token = _callback_handlers.set(scoped)
        try:
            return await asyncio.wait_for(
                self._resume_run_loop(
                    run_id, recover_abandoned=recover_abandoned, **kwargs
                ),
                timeout=remaining,
            )
        except asyncio.TimeoutError:
            raise _agent_types()[1](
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
                return _agent_types()[0](
                    response=last_response,
                    messages=pending.messages,
                    iterations=pending.iteration,
                    max_iterations_reached=False,
                    termination_reason="cancelled",
                    tool_executions=new_tool_executions,
                )
            if outcome == "partial":
                status = "completed"
                return _agent_types()[0](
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




def _agent_types() -> tuple[Any, Any]:
    from slimstack.agents import AgentResult, AgentTimeoutError

    return AgentResult, AgentTimeoutError
