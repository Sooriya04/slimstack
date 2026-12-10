"""Lightweight agent execution loop for SlimStack."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

from slimstack.models import Model
from slimstack.tools.decorators import Tool
from slimstack.tools.registry import ToolRegistry
from slimstack.types.engine import ModelResponse, StreamChunk
from slimstack.types.messages import Message, ToolCall


class AgentResult(BaseModel):
    """The outcome and conversation history of an agent execution loop."""

    model_config = ConfigDict(frozen=True)

    response: ModelResponse
    messages: tuple[Message, ...]
    iterations: int
    max_iterations_reached: bool = False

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

    def _prepare_history(self, input_or_messages: str | Sequence[Message]) -> list[Message]:
        if isinstance(input_or_messages, str):
            history: list[Message] = [Message(role="user", content=input_or_messages)]
        else:
            history = list(input_or_messages)

        if not history:
            raise ValueError("Cannot run agent with empty message history.")

        # Prepend system prompt if provided and not already present
        if self.system_prompt and history[0].role != "system":
            history.insert(0, Message(role="system", content=self.system_prompt))
        return history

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

    async def _execute_tool_calls(
        self,
        tool_calls: Sequence[ToolCall],
    ) -> list[Message]:
        """Execute tool calls concurrently, preserving input order and optional concurrency cap."""
        if self.max_tool_concurrency is None:
            return list(
                await asyncio.gather(
                    *(self.tools.aexecute_to_message(tc) for tc in tool_calls)
                )
            )

        semaphore = asyncio.Semaphore(self.max_tool_concurrency)

        async def _run_bounded(tc: ToolCall) -> Message:
            async with semaphore:
                return await self.tools.aexecute_to_message(tc)

        return list(await asyncio.gather(*(_run_bounded(tc) for tc in tool_calls)))

    async def run(
        self,
        input_or_messages: str | Sequence[Message],
        **kwargs: Any,
    ) -> AgentResult:
        """Run the agent loop until the model returns text or max_iterations is reached."""
        history = self._prepare_history(input_or_messages)

        iteration = 0
        last_response: ModelResponse | None = None

        while iteration < self.max_iterations:
            iteration += 1
            tool_schemas = self.tools.get_schemas() if len(self.tools) > 0 else None

            last_response = await self.model.agenerate(
                history,
                tools=tool_schemas,
                **kwargs,
            )
            history.append(last_response.message)

            # If model returned no tool calls, generation is complete
            if not last_response.message.tool_calls:
                return AgentResult(
                    response=last_response,
                    messages=tuple(history),
                    iterations=iteration,
                    max_iterations_reached=False,
                )

            # Execute all requested tool calls concurrently, preserving order
            history.extend(
                await self._execute_tool_calls(last_response.message.tool_calls)
            )

        # Iteration limit reached without terminal text response
        assert last_response is not None
        return AgentResult(
            response=last_response,
            messages=tuple(history),
            iterations=iteration,
            max_iterations_reached=True,
        )

    async def astream(
        self,
        input_or_messages: str | Sequence[Message],
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream model chunks across tool-calling turns until completion or max_iterations."""
        history = self._prepare_history(input_or_messages)
        iteration = 0

        while iteration < self.max_iterations:
            iteration += 1
            tool_schemas = self.tools.get_schemas() if len(self.tools) > 0 else None

            text_parts: list[str] = []
            tc_accum: dict[int, dict[str, Any]] = {}

            stream = self.model.astream(history, tools=tool_schemas, **kwargs)
            try:
                async for chunk in stream:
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

            tool_calls = self._reconstruct_tool_calls(tc_accum)
            history.append(
                Message(
                    role="assistant",
                    content="".join(text_parts) or None,
                    tool_calls=tool_calls,
                )
            )
            if not tool_calls:
                return

            history.extend(await self._execute_tool_calls(tool_calls))


async def run_agent(
    model: Model,
    input_or_messages: str | Sequence[Message],
    tools: ToolRegistry | Sequence[Tool | Callable[..., Any]] | None = None,
    system_prompt: str | None = None,
    max_iterations: int = 10,
    max_tool_concurrency: int | None = None,
    **kwargs: Any,
) -> AgentResult:
    """Convenience helper to run an agent loop in a single asynchronous call."""
    agent = Agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        max_iterations=max_iterations,
        max_tool_concurrency=max_tool_concurrency,
    )
    return await agent.run(input_or_messages, **kwargs)
