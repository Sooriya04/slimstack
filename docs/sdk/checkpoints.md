# Checkpoints & Recovery

SlimStack provides optional, durable execution checkpoints for Human-in-the-Loop (HITL) workflows via `InterruptedRunState` and the `CheckpointStore` protocol.

## Contracts

### `InterruptedRunState`

Frozen Pydantic v2 model (`checkpoint_version = 1`) storing all JSON-serializable state required to restore and resume a paused `Agent` execution across process restarts:

- `run_id`, `pause_id`, `status` (`running`, `awaiting_approval`, `resuming`, `completed`, `rejected`, `cancelled`, `failed`)
- `iteration`, `tool_executions`, `max_iterations`, `max_tool_executions`
- `messages`, `turn_messages`, `fallback_base`, `fallback_added`
- `pending_calls`, `completed_tool_results`, `resolved_decisions`
- `tool_schema_hashes` (SHA-256 hashes of pending tool schemas)
- `created_at`, `updated_at`

No credentials, API keys, or live Python callables are stored.

### `CheckpointStore` Protocol

```python
class CheckpointStore(Protocol):
    async def save(self, checkpoint: InterruptedRunState) -> None: ...
    async def load(self, run_id: str) -> InterruptedRunState | None: ...
    async def delete(self, run_id: str) -> bool: ...
```

SlimStack includes `InMemoryCheckpointStore` (which serializes to/from JSON via `model_dump_json()` / `model_validate_json()`) for tests and single-process usage. External applications can implement `CheckpointStore` backed by SQLite, PostgreSQL, or object storage.

## Checkpoint Lifecycle & Recovery Workflow

1. Pass `checkpoint_store=store` to `Agent(...)`.
2. When `Agent.run()` or `Agent.astream()` pauses for approval, the checkpoint is saved with `status="awaiting_approval"`. Persistence errors propagate immediately rather than silently claiming durability.
3. After a process restart, instantiate a new `Agent` with the same `tools` and `checkpoint_store`, then call:

```python
from slimstack import (
    Agent,
    ApprovalResponse,
    InMemoryCheckpointStore,
    Model,
    tool,
)

@tool(requires_approval=True)
def delete_item(item_id: str) -> str:
    return f"deleted:{item_id}"

store = InMemoryCheckpointStore()
agent = Agent(model=Model("gpt-4o"), tools=[delete_item], checkpoint_store=store)
paused = await agent.run("Delete item-1")

# After restart on a fresh Agent instance:
fresh_agent = Agent(model=Model("gpt-4o"), tools=[delete_item], checkpoint_store=store)
result = await fresh_agent.resume_from_checkpoint(
    paused.pending_approval.run_id,
    [ApprovalResponse(tool_call_id=paused.pending_approval.pending_calls[0].tool_call.id, decision="approve")],
)
```

## Execution Guarantees & Limitations

- **Schema & Tool Integrity:** Recovery verifies that every pending tool is still registered and that its schema hash matches the checkpoint.
- **Duplicate Execution Prevention:** Completed tool results are preserved in `completed_tool_results`, state transitions are validated (`completed`/`cancelled`/`failed` are terminal), and in-process `resume_from_checkpoint` calls are serialized per `run_id`.
- **Limitations:** The minimal `CheckpointStore` protocol (`save`/`load`/`delete`) does not mandate distributed compare-and-swap locking across multiple processes, and external side effects inside user-defined tools cannot be guaranteed exactly-once if a process crashes mid-tool-execution.
