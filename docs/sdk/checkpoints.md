# SlimStack Checkpointing & Resume Guide

Practical reference for developers and AI coding agents using SlimStack's checkpointing, resume, HITL persistence, and lifecycle management APIs.

---

## Overview

SlimStack checkpointing persists an `Agent` run's execution state at safe boundaries during `Agent.run()` and `Agent.astream()` so interrupted, failed, or cancelled runs can be inspected and resumed without losing conversation history or already-completed tool results.

SlimStack maintains two distinct checkpoint contracts:

- **`AgentState`** — General execution snapshots saved automatically at turn boundaries during `Agent.run()` and `Agent.astream()`. Used by `resume_run()` and `astream_resume_run()`.
- **`InterruptedRunState`** — Human-in-the-Loop (HITL) pause state saved when a tool requires approval (`status="awaiting_approval"`). Used by `resume_from_checkpoint()` and `astream_resume_from_checkpoint()`.

Supported storage backends (all implementing `CheckpointStore`):

- `InMemoryCheckpointStore`
- `JSONLCheckpointStore`
- `SQLiteCheckpointStore`

---

## Quick Start

Construct a checkpoint store and pass it to `Agent(..., checkpoint_store=store)`:

```python
from slimstack import (
    Agent,
    InMemoryCheckpointStore,
    JSONLCheckpointStore,
    Model,
    SQLiteCheckpointStore,
)

model = Model(model_name="gpt-4o-mini", api_key="...")

# 1. In-memory (non-persistent, ideal for tests)
mem_store = InMemoryCheckpointStore()

# 2. JSONL (defaults to "./checkpoints/")
jsonl_store = JSONLCheckpointStore()
# Custom directory:
jsonl_custom = JSONLCheckpointStore(directory="./data/checkpoints")

# 3. SQLite (defaults to "./checkpoints.db")
sqlite_store = SQLiteCheckpointStore()
# Custom path:
sqlite_custom = SQLiteCheckpointStore(path="./data/checkpoints.db")

agent = Agent(model=model, checkpoint_store=sqlite_store)
```

For `SQLiteCheckpointStore`, prefer `async with` or `await store.close()` when shutting down:

```python
async with SQLiteCheckpointStore("./data/checkpoints.db") as store:
    agent = Agent(model=model, checkpoint_store=store)
    result = await agent.run("Summarize today's logs.")
```

---

## Storage Backend Comparison

| Backend | Persistence | Intended Use | Concurrency & Locking |
|---|---|---|---|
| `InMemoryCheckpointStore` | No restart persistence | Unit tests and ephemeral runs | In-process `asyncio.Lock` |
| `JSONLCheckpointStore` | Yes (`agent_states.jsonl`, `hitl_states.jsonl`) | Lightweight local single-process storage | In-process `asyncio.Lock` + `asyncio.to_thread()`; **no cross-process locking** |
| `SQLiteCheckpointStore` | Yes (SQLite DB + WAL) | Transactional persistent storage | `asyncio.Lock` + `threading.Lock` + `BEGIN IMMEDIATE` transactions + WAL + `busy_timeout=5000` |

Both `JSONLCheckpointStore` and `SQLiteCheckpointStore` automatically create parent directories if they do not exist.

---

## Checkpoint Lifecycle

### Core Models

- **`AgentState`** (frozen Pydantic v2):
  - `checkpoint_version: int = CHECKPOINT_VERSION` (`1`)
  - `sequence: int = 0` (monotonically increasing per `run_id`)
  - `run_id: str`
  - `status: CheckpointStatus` (`"running"`, `"awaiting_approval"`, `"resuming"`, `"completed"`, `"rejected"`, `"cancelled"`, `"failed"`)
  - `iteration: int`
  - `messages: tuple[Message, ...]`
  - `turn_messages: tuple[Message, ...]`
  - `pending_tool_calls: tuple[ToolCall, ...]`
  - `completed_tool_results: tuple[tuple[str, Message], ...]`
  - `tool_executions: int`
  - `created_at: str`, `updated_at: str` (UTC ISO-8601)
- **`InterruptedRunState`** (frozen Pydantic v2):
  - Stores HITL pause metadata (`pause_id`, `run_id`, `status`, `pending_calls`, `resolved_decisions`, `tool_schema_hashes`, `fallback_base`, `fallback_added`, `messages`, `turn_messages`, `tool_executions`, `created_at`, `updated_at`).

### Save Boundaries in `Agent.run()` and `Agent.astream()`

When `checkpoint_store` is configured, `Agent` persists `AgentState` at 6 safe boundaries with an incrementing `sequence`:

1. **Before model execution** (`status="running"`, `pending_tool_calls=()`).
2. **After complete tool calls are received** (`status="running"`, `pending_tool_calls=(...)`). In `astream()`, this happens only after the stream finishes and `ToolCallDelta` chunks are fully reconstructed — incomplete streaming deltas are never checkpointed.
3. **After tool execution results are collected** (`status="running"`, `pending_tool_calls=()`, `completed_tool_results=(...)`).
4. **On completion or HITL pause** (`status="completed"` or `"awaiting_approval"`).
5. **On failure** (`status="failed"`).
6. **On cancellation** (`status="cancelled"`, shielded save before re-raising `asyncio.CancelledError` / `GeneratorExit`).

All stores reject unsupported `checkpoint_version`, stale sequences (`state.sequence <= existing.sequence`), and invalid status transitions with `CheckpointError`.

---

## Resume Execution

### Resuming After Restart (`Agent.resume_run` and `Agent.astream_resume_run`)

```python
import asyncio
from slimstack import Agent, Model, SQLiteCheckpointStore

async def main() -> None:
    model = Model(model_name="gpt-4o-mini", api_key="...")

    async with SQLiteCheckpointStore("./data/checkpoints.db") as store:
        agent = Agent(model=model, checkpoint_store=store)

        # Inspect stored runs to find an interrupted run_id
        failed_runs = await store.list_states(status="failed", limit=10)
        if not failed_runs:
            return
        run_id = failed_runs[0].run_id

        # Non-streaming resume
        result = await agent.resume_run(run_id)
        print(result.response.message.content)

asyncio.run(main())
```

Streaming resume:

```python
async with SQLiteCheckpointStore("./data/checkpoints.db") as store:
    agent = Agent(model=model, checkpoint_store=store)
    async for chunk in agent.astream_resume_run(run_id):
        if chunk.delta:
            print(chunk.delta, end="", flush=True)
```

### How Recovery Works

- Preserves the original `run_id`, `created_at`, `messages`, `turn_messages`, `iteration`, and `tool_executions`.
- Claims the checkpoint atomically by incrementing `sequence` and transitioning to `"resuming"`.
- Reuses `completed_tool_results` and executes only remaining `pending_tool_calls`, preserving original tool-call order and `max_tool_executions` / `max_iterations` budgets.
- Restores `turn_messages` without duplicating `Memory` persistence.

### Recovering Abandoned `"resuming"` Runs

If a worker crashes while `status == "resuming"`, subsequent `resume_run(run_id)` calls fail with `CheckpointError` by default to prevent concurrent claims. After verifying the previous worker is gone (e.g., via `inspect_run_recovery()` or `list_abandoned_runs()`), pass `recover_abandoned=True`:

```python
info = await agent.inspect_run_recovery(run_id, stale_after_seconds=300.0)
if info and info.is_abandoned and info.requires_recover_abandoned:
    result = await agent.resume_run(run_id, recover_abandoned=True)
```

---

## Human-in-the-Loop Compatibility

General resume (`resume_run` / `astream_resume_run`) and HITL resume are intentionally separate:

- **In-memory HITL resume:** `agent.resume(state, decisions)` / `agent.astream_resume(state, decisions)`
- **Checkpoint-backed HITL resume:** `agent.resume_from_checkpoint(run_id, decisions)` / `agent.astream_resume_from_checkpoint(run_id, decisions)`

Calling `resume_run(run_id)` or `astream_resume_run(run_id)` on a checkpoint with `status == "awaiting_approval"` raises `CheckpointError` directing you to `resume_from_checkpoint()`.

```python
from slimstack import ApprovalResponse

result = await agent.resume_from_checkpoint(
    run_id,
    [ApprovalResponse(tool_call_id="call_1", decision="approve")],
)
```

---

## Inspection & Management

### Agent Helpers

- `await agent.load_checkpoint(run_id) -> AgentState | None` — Read-only load; never executes tools.
- `await agent.inspect_run_recovery(run_id, *, stale_after_seconds=300.0, now=None) -> RunRecoveryInfo | None` — Returns recovery eligibility and abandonment status without mutating state.

### Store Listing & Inspection

```python
# Lightweight metadata (CheckpointSummary) without loading full message histories
recent = await store.list_states(limit=20, offset=0)
failed = await store.list_states(status="failed", limit=10)
hitl_waiting = await store.list_checkpoints(status="awaiting_approval")

# Detect potentially abandoned 'running' or 'resuming' runs
abandoned = await store.list_abandoned_runs(stale_after_seconds=300.0, limit=20)
for info in abandoned:
    print(info.run_id, info.status, info.inactive_seconds, info.reason)
```

### Explicit Deletion & Cleanup

Active and approval-pending statuses (`"running"`, `"resuming"`, `"awaiting_approval"`) are protected by default:

```python
# Delete AgentState + HITL checkpoint for a terminal/failed/cancelled run
deleted = await store.delete_run(run_id)

# Delete only AgentState while keeping HITL checkpoint
deleted_state_only = await store.delete_run(run_id, include_hitl=False)

# Delete only HITL checkpoint independently
deleted_hitl = await store.delete_hitl_checkpoint(run_id)

# Override protection explicitly (use with caution)
await store.delete_run(run_id, force=True)
```

*(Note: `store.delete(run_id)` remains available on `CheckpointStore` for low-level backward compatibility and deletes both records unconditionally.)*

---

## Retention Policies

Cleanup is **always explicit** — SlimStack never runs background schedulers or automatic deletion timers.

```python
from slimstack import RetentionPolicy

# Option 1: Direct parameters
summary = await store.cleanup(
    max_age_days=30,
    max_terminal_checkpoints=100,
)

# Option 2: Reusable RetentionPolicy
policy = RetentionPolicy(
    max_age_days=30,
    max_terminal_checkpoints=100,
    statuses=("completed", "failed", "cancelled", "rejected"),
)
summary = await store.cleanup(policy=policy)

print(summary.deleted_count, summary.retained_count, summary.protected_retained_count)
```

- Protected statuses (`"running"`, `"resuming"`, `"awaiting_approval"`) are **never** deleted by retention policies (`RetentionPolicy` rejects them in `statuses`).
- Calling `await store.cleanup()` with no age or count limits deletes all checkpoints in `("completed", "rejected", "cancelled", "failed")` while retaining protected states.

---

## Reliability & Limitations

- **At-least-once tool execution:** SlimStack cannot guarantee exactly-once execution for arbitrary external tools. If a process crashes after a tool's external side effect finishes but before boundary-3 checkpoint persistence, resuming will re-execute that tool. Use tool-level idempotency keys (e.g., keyed by `(run_id, tool_call_id)`) for non-idempotent external actions.
- **JSONL backend:** Intended for lightweight single-process use only (`asyncio.Lock`). Incomplete trailing lines without `\n` from a mid-write crash are safely ignored; complete corrupted lines raise `CheckpointError`. Deletions and `cleanup()` append tombstone records without automatic file compaction, so files grow over time.
- **SQLite backend:** Uses `BEGIN IMMEDIATE` transactions, WAL mode, `synchronous=FULL`, and `busy_timeout=5000` off the event loop via `asyncio.to_thread()`. Call `await store.close()` (or `async with`) to release the connection cleanly.
- **Abandoned runs & leases:** There are no distributed leases or background heartbeat workers. Detection relies on `updated_at` inactivity (`stale_after_seconds`), and cross-instance recovery relies on optimistic `sequence` checks (`recover_abandoned=True`).

---

## Complete API Reference

| Symbol | Role |
|---|---|
| `CHECKPOINT_VERSION` | Current schema version (`1`) |
| `CheckpointStatus` | `"running" \| "awaiting_approval" \| "resuming" \| "completed" \| "rejected" \| "cancelled" \| "failed"` |
| `AgentState` | Immutable general execution snapshot |
| `InterruptedRunState` | Immutable HITL pause snapshot |
| `CheckpointSummary` | Lightweight metadata returned by `list_states()` / `list_checkpoints()` |
| `RetentionPolicy` | Frozen retention configuration (`max_age_days`, `max_terminal_checkpoints`, `statuses`) |
| `CleanupResult` | Frozen summary (`deleted_count`, `retained_count`, `protected_retained_count`, `deleted_run_ids`) |
| `RunRecoveryInfo` | Frozen inspection report (`is_abandoned`, `resumable`, `requires_recover_abandoned`, `requires_hitl_approval`, `reason`) |
| `assess_run_recovery` | Pure helper assessing an `AgentState` for abandonment and recovery eligibility |
| `CheckpointError` | Raised on missing, corrupted, stale, incompatible, or protected checkpoints |
| `CheckpointStore` | Core async protocol (`save`, `load`, `delete`, `save_state`, `load_state`) |
| `InMemoryCheckpointStore` | Non-persistent in-memory store |
| `JSONLCheckpointStore` | Append-only local JSONL store (default `"./checkpoints"`) |
| `SQLiteCheckpointStore` | Transactional SQLite store (default `"./checkpoints.db"`) |
| `Agent.load_checkpoint` | Read-only `AgentState` loader |
| `Agent.inspect_run_recovery` | Read-only `RunRecoveryInfo` inspector |
| `Agent.resume_run` | Non-streaming general `AgentState` resume |
| `Agent.astream_resume_run` | Streaming general `AgentState` resume |
| `Agent.resume_from_checkpoint` | Non-streaming HITL resume |
| `Agent.astream_resume_from_checkpoint` | Streaming HITL resume |

---

## Using Checkpointing from an AI Coding Agent

When modifying or operating a SlimStack codebase, follow these rules:

1. **Identify the backend:** Use `InMemoryCheckpointStore` for tests, `JSONLCheckpointStore(directory=...)` for simple single-process local runs, and `SQLiteCheckpointStore(path=...)` when durability or multi-instance contention matters.
2. **Wire `Agent` explicitly:** Pass `checkpoint_store=store` to `Agent(...)`. Close `SQLiteCheckpointStore` via `async with` or `await store.close()`.
3. **Preserve `run_id`:** Never generate a new `run_id` when resuming; pass the checkpoint's `run_id` to the resume method.
4. **Inspect before acting:** Call `agent.inspect_run_recovery(run_id)` or `store.list_states()` before resuming or deleting.
5. **Never force-delete unprompted:** Use `store.delete_run(run_id)` and `store.cleanup(...)` without `force=True` unless the user explicitly asks to delete an active or approval-pending run.
6. **Respect execution guarantees:** Never assume exactly-once tool execution for external side effects; respect JSONL's single-process boundary.

### Quick Decision Guide

| Situation | API to Use |
|---|---|
| Resume failed or cancelled run | `await agent.resume_run(run_id)` / `agent.astream_resume_run(run_id)` |
| Resume run paused for human approval (`awaiting_approval`) | `await agent.resume_from_checkpoint(run_id, decisions)` |
| Check if a `running`/`resuming` run is stale/crashed | `await agent.inspect_run_recovery(run_id, stale_after_seconds=...)` |
| Resume a crashed `resuming` run after verifying no worker is active | `await agent.resume_run(run_id, recover_abandoned=True)` |
| List runs without loading full message history | `await store.list_states(...)` / `await store.list_checkpoints(...)` |
| Clean up old terminal checkpoints safely | `await store.cleanup(max_age_days=..., max_terminal_checkpoints=...)` |
