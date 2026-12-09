# `slimstack.tools`

Schema reflection, argument validation, and safe in-process tool execution.

```python
from slimstack import Tool, ToolError, ToolRegistry, ToolResult, tool
# or
from slimstack.tools import Tool, ToolError, ToolRegistry, ToolResult, tool
```

---

## `@tool` & `Tool`

- `@tool` wraps sync/async functions, callable class instances, or `functools.partial` into a `Tool` with an OpenAI-compatible JSON schema generated via Pydantic `create_model`.
- Preserves `Annotated[..., Field(...)]` constraints, default values, docstring descriptions, and positional-only (`/`) parameters.
- `ToolError` (`ValueError` subclass) is raised on invalid tool definitions or execution errors.

---

## `ToolRegistry` & `ToolResult`

```python
ToolRegistry(tools: Sequence[Tool | Callable[..., Any]] | None = None)
```

- `register(fn_or_tool=None, *, override: bool = False)` — works as `@registry.register` or `@registry.register(override=True)`.
- `execute(tool_call: ToolCall) -> ToolResult` / `async aexecute(tool_call: ToolCall) -> ToolResult` — validates arguments with Pydantic and contains exceptions inside `ToolResult(tool_call_id, name, content, success, error, raw_output)`.
- `execute_to_message(tool_call: ToolCall) -> Message` / `async aexecute_to_message(tool_call: ToolCall) -> Message` — converts results directly into `role="tool"` `Message`s.

## Example

```python
from slimstack import ToolCall, ToolRegistry, tool

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

registry = ToolRegistry([add])
result = registry.execute(ToolCall(id="1", name="add", arguments={"a": 2, "b": 3}))
```
