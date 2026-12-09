# `slimstack.tools`

Schema reflection, argument validation, and safe in-process tool execution.

## Public API
- `@tool`: Decorator turning sync/async functions, callable instances, or `functools.partial` into `Tool`s with OpenAI-compatible JSON schemas via Pydantic `create_model`.
- `Tool`: Frozen tool definition and schema wrapper.
- `ToolRegistry`: Registers tools (`@registry.register(override=True)`), validates arguments, and dispatches `execute()` / `aexecute()` with exception containment.
- `ToolResult(tool_call_id, name, content, success, error, raw_output)` & `ToolError`: Structured execution result and tool-level exception.

## Example
```python
from slimstack import ToolRegistry, tool

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b
```
