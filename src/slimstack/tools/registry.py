"""Tool registry and execution engine for SlimStack."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

from slimstack._http import _validate_timeout
from slimstack.tools.decorators import Tool, ToolError, tool
from slimstack.types.messages import Message, ToolCall


def _format_output(output: Any) -> str:
    """Safely format tool execution output to a string for model consumption."""
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    if isinstance(output, BaseModel):
        return output.model_dump_json()
    try:
        return json.dumps(output, default=str)
    except Exception:
        return str(output)


class ToolResult(BaseModel):
    """The result of executing a ToolCall."""

    model_config = ConfigDict(frozen=True)

    tool_call_id: str
    name: str
    content: str
    success: bool
    error: str | None = None
    raw_output: Any = None

    def to_message(self) -> Message:
        """Convert this execution result into a SlimStack tool message."""
        return Message(
            role="tool",
            content=self.content,
            tool_call_id=self.tool_call_id,
        )


class ToolRegistry:
    """Registry and execution engine for callable Tool objects."""

    def __init__(self, tools: Sequence[Tool | Callable[..., Any]] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        if tools:
            for t in tools:
                self.register(t)

    def register(
        self,
        tool_or_func: Tool | Callable[..., Any] | None = None,
        *,
        override: bool = False,
    ) -> Any:
        """Register a Tool or ordinary function.

        Can be called directly or used as a decorator with or without arguments:
            registry.register(my_tool)
            @registry.register
            def my_func(): ...
            @registry.register(override=True)
            def my_func(): ...

        Raises ToolError if a tool with the same name exists and override is False.
        """
        if tool_or_func is not None:
            t = tool_or_func if isinstance(tool_or_func, Tool) else tool(tool_or_func)
            if t.name in self._tools and not override:
                raise ToolError(
                    f"Tool '{t.name}' is already registered. Set override=True to replace it."
                )
            self._tools[t.name] = t
            return t

        def decorator(fn: Tool | Callable[..., Any]) -> Tool:
            return self.register(fn, override=override)

        return decorator

    def get(self, name: str) -> Tool | None:
        """Look up a registered tool by name, returning None if not found."""
        return self._tools.get(name)

    def __getitem__(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered.")
        return self._tools[name]

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def list_tools(self) -> list[Tool]:
        """Return a list of all registered Tool instances."""
        return list(self._tools.values())

    def get_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible JSON function schemas for all registered tools."""
        return [t.schema for t in self._tools.values()]

    @staticmethod
    def _error_result(
        tool_call: ToolCall,
        content: str,
        error: str | None = None,
    ) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            content=content,
            success=False,
            error=content if error is None else error,
            raw_output=None,
        )

    @staticmethod
    def _success_result(tool_call: ToolCall, output: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            content=_format_output(output),
            success=True,
            error=None,
            raw_output=output,
        )

    def _prepare_call(
        self,
        tool_call: ToolCall,
        *,
        allow_async: bool,
    ) -> tuple[Tool, dict[str, Any]] | ToolResult:
        t = self.get(tool_call.name)
        if t is None:
            return self._error_result(
                tool_call,
                f"Error: Tool '{tool_call.name}' is not registered.",
            )
        if not allow_async and t.is_async:
            return self._error_result(
                tool_call,
                f"Error: Tool '{tool_call.name}' is asynchronous and cannot be executed "
                "synchronously. Use aexecute() or run within an async Agent.",
            )
        try:
            validated_kwargs = t.validate_arguments(tool_call.arguments)
        except Exception as exc:
            return self._error_result(
                tool_call,
                f"Error: Invalid arguments for tool '{tool_call.name}': {exc}",
                error=str(exc),
            )
        return t, validated_kwargs

    def execute(self, tool_call: ToolCall) -> ToolResult:
        """Execute a ToolCall synchronously by resolving the tool name and validating arguments."""
        prepared = self._prepare_call(tool_call, allow_async=False)
        if isinstance(prepared, ToolResult):
            return prepared
        t, validated_kwargs = prepared
        try:
            return self._success_result(tool_call, t.call_with_kwargs(validated_kwargs))
        except Exception as exc:
            return self._error_result(
                tool_call,
                f"Error executing tool '{tool_call.name}': {exc}",
                error=str(exc),
            )

    async def aexecute(
        self,
        tool_call: ToolCall,
        *,
        timeout: float | None = None,
    ) -> ToolResult:
        """Execute a ToolCall asynchronously (supports both sync and async tools)."""
        validated_timeout = _validate_timeout(timeout, "timeout")
        prepared = self._prepare_call(tool_call, allow_async=True)
        if isinstance(prepared, ToolResult):
            return prepared
        t, validated_kwargs = prepared
        try:
            coro = t.acall_with_kwargs(validated_kwargs)
            output = (
                await asyncio.wait_for(coro, timeout=validated_timeout)
                if validated_timeout is not None
                else await coro
            )
            return self._success_result(tool_call, output)
        except asyncio.TimeoutError:
            return self._error_result(
                tool_call,
                f"Error: Tool '{tool_call.name}' timed out after {validated_timeout}s.",
                error=f"Timed out after {validated_timeout}s",
            )
        except Exception as exc:
            return self._error_result(
                tool_call,
                f"Error executing tool '{tool_call.name}': {exc}",
                error=str(exc),
            )

    def execute_to_message(self, tool_call: ToolCall) -> Message:
        """Execute a ToolCall synchronously and directly return a SlimStack Message."""
        return self.execute(tool_call).to_message()

    async def aexecute_to_message(
        self,
        tool_call: ToolCall,
        *,
        timeout: float | None = None,
    ) -> Message:
        """Execute a ToolCall asynchronously and directly return a SlimStack Message."""
        result = await self.aexecute(tool_call, timeout=timeout)
        return result.to_message()
