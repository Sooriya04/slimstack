# Agent Execution Loop (`slimstack.agents`)

The `slimstack.agents` module provides the autonomous execution loop connecting `Model` generation, `Message` and `ToolCall` contracts, and `ToolRegistry` execution.

---

## 1. Quickstart & Command-Line Usage

```bash
uv run python -c '
import asyncio
from slimstack import Agent, Model, ToolRegistry, tool

# 1. Define tools
registry = ToolRegistry()

@registry.register
def get_weather(location: str) -> str:
    """Get current weather for a city."""
    return f"Weather in {location}: Sunny, 22°C"

# 2. Instantiate Model and Agent
model = Model(model="gpt-4o-mini", api_key="dummy-key")
agent = Agent(
    model=model,
    tools=registry,
    system_prompt="You are a helpful assistant with access to real-time tools.",
    max_iterations=5,
)

# 3. Run the agent (async)
async def main():
    result = await agent.run("What is the weather in Paris?")
    print("Response:", result.content)
    print("Iterations:", result.iterations)
    print("Total Messages:", len(result.messages))

# asyncio.run(main())
'
```

---

## 2. API Reference

### `Agent(model, tools=None, system_prompt=None, max_iterations=10, ...)`
The core autonomous agent coordinator.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `Model` | Required | Model instance used for chat completion generation. |
| `tools` | `ToolRegistry \| Sequence[Tool \| Callable] \| None` | `None` | Tool registry or collection of tools. |
| `system_prompt` | `str \| None` | `None` | Optional system instruction prepended to conversation history. |
| `max_iterations` | `int` | `10` | Maximum reasoning/tool execution turns allowed. Must be $\ge 1$. |
| `approval_policy` | `ApprovalPolicy \| None` | `None` | Optional async policy evaluating `ApprovalRequest` batches before tool execution. |
| `checkpoint_store` | `CheckpointStore \| None` | `None` | Optional store for persisting `AgentState` and paused `InterruptedRunState` runs. |

#### Methods

- **`await agent.run(input_or_messages, *, callbacks=None, **kwargs) -> AgentResult`**
  Executes the agent loop until the model returns a final response, pauses for approval (`termination_reason="awaiting_approval"`), or hits `max_iterations`.
- **`async for chunk in agent.astream(input_or_messages, *, callbacks=None, **kwargs) -> AsyncIterator[StreamChunk]`**
  Streams `StreamChunk` deltas across tool-calling turns; yields a chunk with `finish_reason="awaiting_approval"` when paused.
- **`await agent.resume(state, decisions, *, callbacks=None) -> AgentResult`**
  Applies `Sequence[ApprovalResponse]` (`approve`, `reject`, `edit`, `cancel`) to a paused `AgentResult` or `PendingExecution` and continues execution.
- **`async for chunk in agent.astream_resume(state, decisions, *, callbacks=None) -> AsyncIterator[StreamChunk]`**
  Streaming counterpart to `resume()`.
- **`await agent.resume_from_checkpoint(run_id, decisions, *, callbacks=None) -> AgentResult`** / **`astream_resume_from_checkpoint(...)`**
  Loads an `InterruptedRunState` from `checkpoint_store`, verifies registered tools and schema hashes, and resumes HITL execution.
- **`await agent.resume_run(run_id, *, callbacks=None, recover_abandoned=False, **kwargs) -> AgentResult`** / **`astream_resume_run(...)`**
  Resumes an interrupted, failed, or cancelled `AgentState` run from `checkpoint_store` (pass `recover_abandoned=True` only for stale `"resuming"` runs).
- **`await agent.load_checkpoint(run_id) -> AgentState | None`** / **`inspect_run_recovery(run_id, *, stale_after_seconds=300.0, now=None) -> RunRecoveryInfo | None`**
  Read-only checkpoint inspection without executing tools. See [Checkpoints & Recovery](checkpoints.md).
- **`agent.as_tool(name, description, *, requires_approval=False, return_result=False) -> Tool`**
  Exposes this `Agent` (or any `RunnableAgent`) as a standard `Tool` taking `task: str`, preserving the child's configuration. When `return_result=False` (default), returns `parsed_output` or text `content`; when `return_result=True`, returns a frozen `DelegationResult` with `agent_name`, `run_id`, `content`, `parsed_output`, `iterations`, `tool_executions`, and `termination_reason`. Underlying child failures raise `DelegationError` (isolated by `ToolRegistry` into `ToolResult(success=False)`), while `asyncio.CancelledError` propagates directly.

### Agent Composition Syntax

```python
from slimstack import Agent, DelegationResult, Model, RunnableAgent

researcher = Agent(
    model=Model(model_name="gpt-4o-mini", api_key="..."),
    system_prompt="Research facts concisely.",
)
assert isinstance(researcher, RunnableAgent)

# Simple text/structured output tool
research_tool = researcher.as_tool(
    name="research",
    description="Research a given topic.",
)

# Metadata-rich DelegationResult tool
detailed_tool = researcher.as_tool(
    name="research_detailed",
    description="Research a topic and return execution metadata.",
    return_result=True,
)

coordinator = Agent(
    model=Model(model_name="gpt-4o", api_key="..."),
    tools=[research_tool],
)
result = await coordinator.run("Summarize SlimStack's checkpointing.")
```

### Multi-Agent Coordination (`run_parallel_agents` & `run_sequential_agents`)

- **`await run_parallel_agents(tasks, *, max_concurrency=None, context=None) -> list[DelegationResult]`**
  Runs `(agent, input)` or `(agent, input, task_context)` tuples concurrently using a bounded worker pool when `max_concurrency` is set, preserving input order. Fails fast on the first error (cancelling and awaiting remaining workers before raising `DelegationError`) and propagates `asyncio.CancelledError`.
- **`await run_sequential_agents(tasks, *, context=None) -> list[DelegationResult]`**
  Runs `(agent, input)`, `(agent, formatter_fn)`, or `agent` steps in order, automatically passing the previous `DelegationResult`'s `parsed_output` (JSON-serialized) or `content` to the next agent. Optional `context` (`str`, `Mapping`, or `Sequence[Message]`) is prepended without mutating caller data.
- **Isolated vs. Shared Memory:** Child agents have isolated memory by default (`memory=None` or separate `Memory` instances). When a `Memory` instance is explicitly shared across concurrent agents, `load_memory_messages()` and `persist_memory_turn()` serialize access per memory instance via a `WeakKeyDictionary` lock so concurrent writes and rollbacks cannot interleave or corrupt state.
- **Delegation Safety (`DelegationPolicy`):** Pass `delegation_policy=DelegationPolicy(max_depth=..., max_delegated_tasks=..., run_timeout=...)` to `Agent(...)` or `policy=...` to `as_tool()`, `run_parallel_agents()`, and `run_sequential_agents()`.
  - **Depth:** Root execution is depth `0`; each nested delegation increments depth by `1`. Exceeding `max_depth` raises `DelegationError`.
  - **Cycle Prevention:** Tracks active agent identities (`id(agent)`) in a `ContextVar` to reject `A -> A` and `A -> B -> A` cycles with `DelegationError`.
  - **Task Budget:** All parallel and nested children in a run tree share one atomic `max_delegated_tasks` counter; failed or cancelled attempts still consume their reserved slot.
  - **Timeout & Cancellation:** Parent deadlines propagate downward and are never extended by children. Timeouts raise `AgentTimeoutError` (distinct from `DelegationError`), and `asyncio.CancelledError` propagates across all nested/parallel tasks without leaving orphaned workers.
- **Dependency-based workflows:** A formal DAG engine is intentionally deferred; compose `run_parallel_agents()` and `run_sequential_agents()` directly in Python for fan-out/fan-in pipelines:

```python
from slimstack import run_parallel_agents, run_sequential_agents

# Fan-out parallel research, then sequential analysis -> report
r_a, r_b = await run_parallel_agents(
    [(research_a, "SQLite"), (research_b, "JSONL")],
    max_concurrency=2,
)
pipeline = await run_sequential_agents([
    (analyst, f"{r_a.content}\n\n{r_b.content}"),
    reporter,
])
```

### Human-in-the-Loop (HITL) Syntax

```python
from slimstack import Agent, ApprovalResponse, Model, tool

@tool(requires_approval=True)
def transfer(amount: float, to: str) -> str:
    return f"sent {amount} to {to}"

agent = Agent(model=Model("gpt-4o"), tools=[transfer])
paused = await agent.run("Send 100 to Alice")

if paused.termination_reason == "awaiting_approval" and paused.pending_approval:
    call_id = paused.pending_approval.pending_calls[0].tool_call.id
    resumed = await agent.resume(
        paused,
        [ApprovalResponse(tool_call_id=call_id, decision="edit", modified_arguments={"amount": 50.0, "to": "Alice"})],
    )
```

Supported `ApprovalDecision` values: `"approve"`, `"reject"`, `"edit"` (requires `modified_arguments`), and `"cancel"`. See [Checkpoints & Recovery](checkpoints.md) for process-restart persistence.

### `run_agent(model, input_or_messages, tools=None, system_prompt=None, max_iterations=10, ...) -> AgentResult`
Convenience helper function that instantiates an `Agent` and executes `run(...)` in a single call.

### `AgentResult`
A frozen Pydantic model representing the completed or paused agent execution:

| Field | Type | Description |
|---|---|---|
| `response` | `Message` | Final assistant response returned by the model. |
| `messages` | `tuple[Message, ...]` | Complete, immutable history of messages exchanged during the run. |
| `iterations` | `int` | Number of model generation turns executed. |
| `max_iterations_reached` | `bool` | `True` if execution halted because `max_iterations` was hit. |
| `termination_reason` | `str` | `"completed"`, `"max_iterations"`, `"awaiting_approval"`, or `"cancelled"`. |
| `pending_approval` | `ApprovalRequest \| None` | Pending tool calls when `termination_reason == "awaiting_approval"`. |
| `pending_state` | `PendingExecution \| None` | In-memory pause snapshot passed to `resume()` / `astream_resume()`. |
| `content` | `str` | Property shortcut accessing `self.response.content or ""`. |

---

## 3. Loop Execution & Safety Guarantees

1. **Non-Mutating History:** Caller message lists are copied and never mutated in place.
2. **Multi-Tool Support:** Multiple parallel tool calls within a single assistant message are executed in sequence, generating matching `role="tool"` responses referencing each corresponding `tool_call_id`.
3. **Graceful Tool Failure Handling:** Tool execution errors (validation failures or caught exceptions) return structured error messages back to the model rather than crashing the loop, enabling the model to recover or self-correct.
4. **Infinite Loop Protection:** Bounded strictly by `max_iterations`. When the limit is reached without a terminal text response, `max_iterations_reached` is set to `True` and the latest assistant message is returned.
