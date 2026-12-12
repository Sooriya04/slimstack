"""Tests for Phase 8C human decisions and execution resumption."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from slimstack import (
    Agent,
    ApprovalResponse,
    ConversationBufferMemory,
    Model,
    ToolStartEvent,
    tool,
)


def _mock_model(responses: list[dict[str, Any]], recorded: list[dict[str, Any]] | None = None) -> Model:
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read())
        if recorded is not None:
            recorded.append(body)
        payload = next(it)
        if body.get("stream"):
            sse = f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n".encode()
            return httpx.Response(200, content=sse)
        return httpx.Response(200, json=payload)

    return Model(
        model_name="test-model",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _tc_resp(calls: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for cid, name, args in calls
                    ],
                }
            }
        ]
    }


def _stream_tc_resp(calls: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": idx,
                            "id": cid,
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for idx, (cid, name, args) in enumerate(calls)
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ]
    }


def _text_resp(text: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


@pytest.mark.asyncio
async def test_resume_approve_reject_and_edit_mixed_batch_with_ordering() -> None:
    executed: list[tuple[str, Any]] = []

    @tool
    def safe_log(msg: str) -> str:
        executed.append(("safe_log", msg))
        return f"logged:{msg}"

    @tool(requires_approval=True)
    def write_file(path: str, count: int) -> str:
        executed.append(("write_file", (path, count)))
        return f"wrote:{path}:{count}"

    @tool(requires_approval=True)
    def delete_file(path: str) -> str:
        executed.append(("delete_file", path))
        return f"deleted:{path}"

    recorded: list[dict[str, Any]] = []
    mem = ConversationBufferMemory()
    model = _mock_model(
        [
            _tc_resp(
                [
                    ("c1", "safe_log", {"msg": "start"}),
                    ("c2", "delete_file", {"path": "/etc/passwd"}),
                    ("c3", "write_file", {"path": "/tmp/raw", "count": 99}),
                    ("c4", "write_file", {"path": "/tmp/ok", "count": 1}),
                ]
            ),
            _text_resp("Completed safely"),
        ],
        recorded,
    )
    agent = Agent(
        model=model,
        tools=[safe_log, write_file, delete_file],
        memory=mem,
        max_tool_concurrency=2,
    )

    paused = await agent.run("Do batch")
    assert paused.awaiting_approval is True
    assert executed == []

    resumed = await agent.resume(
        paused,
        [
            ApprovalResponse(tool_call_id="c2", decision="reject", reason="Forbidden path"),
            ApprovalResponse(
                tool_call_id="c3",
                decision="edit",
                modified_arguments={"path": "/tmp/safe", "count": 2},
            ),
            ApprovalResponse(tool_call_id="c4", decision="approve"),
        ],
    )

    assert resumed.content == "Completed safely"
    assert resumed.termination_reason == "completed"
    # c1 (safe) + c3 (edited) + c4 (approved) ran; c2 (rejected) did not
    assert resumed.tool_executions == 3
    assert ("delete_file", "/etc/passwd") not in executed
    assert ("write_file", ("/tmp/safe", 2)) in executed
    assert ("write_file", ("/tmp/ok", 1)) in executed
    assert ("safe_log", "start") in executed

    # Original tool_calls order [c1, c2, c3, c4] preserved in model Turn 2 messages
    turn2_msgs = recorded[1]["messages"]
    tool_msgs = [m for m in turn2_msgs if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2", "c3", "c4"]
    assert "rejected" in tool_msgs[1]["content"].lower()
    assert "Forbidden path" in tool_msgs[1]["content"]
    assert tool_msgs[2]["content"] == "wrote:/tmp/safe:2"

    # Memory persisted only after resumed run completed
    stored = await mem.get_messages()
    assert len(stored) == 7  # user + assistant(4 tc) + 4 tool + final assistant

    # Re-submitting same paused state is rejected
    with pytest.raises(ValueError, match="already been resolved"):
        await agent.resume(paused, [ApprovalResponse(tool_call_id="c4", decision="approve")])


@pytest.mark.asyncio
async def test_resume_edit_validation_preserves_state_on_invalid_arguments() -> None:
    executed: list[str] = []

    @tool(requires_approval=True)
    def update_count(path: str, count: int) -> str:
        executed.append(f"{path}:{count}")
        return "ok"

    model = _mock_model(
        [_tc_resp([("c1", "update_count", {"path": "/tmp/a", "count": 1})]), _text_resp("Done")]
    )
    agent = Agent(model=model, tools=[update_count])
    paused = await agent.run("Update")

    # Missing required field 'count'
    with pytest.raises(ValidationError):
        await agent.resume(
            paused,
            [ApprovalResponse(tool_call_id="c1", decision="edit", modified_arguments={"path": "/tmp/b"})],
        )
    # Wrong type
    with pytest.raises(ValidationError):
        await agent.resume(
            paused,
            [
                ApprovalResponse(
                    tool_call_id="c1",
                    decision="edit",
                    modified_arguments={"path": "/tmp/b", "count": "not_int"},
                )
            ],
        )
    assert executed == []

    # State remains recoverable with valid edit (extra hallucinated field ignored per schema)
    res = await agent.resume(
        paused,
        [
            ApprovalResponse(
                tool_call_id="c1",
                decision="edit",
                modified_arguments={"path": "/tmp/b", "count": 5, "extra_ignored": True},
            )
        ],
    )
    assert res.content == "Done"
    assert executed == ["/tmp/b:5"]


@pytest.mark.asyncio
async def test_resume_partial_decisions_cancel_and_validation_errors() -> None:
    executed: list[str] = []

    @tool(requires_approval=True)
    def step(name: str) -> str:
        executed.append(name)
        return f"step:{name}"

    mem = ConversationBufferMemory()
    model = _mock_model([_tc_resp([("c1", "step", {"name": "one"}), ("c2", "step", {"name": "two"})])])
    agent = Agent(model=model, tools=[step], memory=mem)

    paused = await agent.run("Run two steps")

    # Unknown / duplicate errors
    with pytest.raises(ValueError, match="Unknown tool_call_id"):
        await agent.resume(paused, [ApprovalResponse(tool_call_id="nope", decision="approve")])
    with pytest.raises(ValueError, match="Duplicate"):
        await agent.resume(
            paused,
            [
                ApprovalResponse(tool_call_id="c1", decision="approve"),
                ApprovalResponse(tool_call_id="c1", decision="reject"),
            ],
        )

    # Partial decision approves c1 only -> c1 executes, c2 still awaiting_approval
    partial = await agent.resume(paused, [ApprovalResponse(tool_call_id="c1", decision="approve")])
    assert partial.awaiting_approval is True
    assert partial.tool_executions == 1
    assert executed == ["one"]
    assert partial.pending_approval is not None
    assert [p.tool_call.id for p in partial.pending_approval.pending_calls] == ["c2"]

    # Already-resolved c1 rejected
    with pytest.raises(ValueError, match="already resolved"):
        await agent.resume(partial, [ApprovalResponse(tool_call_id="c1", decision="approve")])

    # Cancelling c2 stops cleanly without running c2 or re-running c1 or persisting memory
    cancelled = await agent.resume(partial, [ApprovalResponse(tool_call_id="c2", decision="cancel")])
    assert cancelled.termination_reason == "cancelled"
    assert cancelled.tool_executions == 1
    assert executed == ["one"]
    assert await mem.get_messages() == []


@pytest.mark.asyncio
async def test_astream_resume_with_events_and_memory() -> None:
    executed: list[str] = []
    events: list[Any] = []

    @tool(requires_approval=True)
    async def async_task(val: str) -> str:
        await asyncio.sleep(0.01)
        executed.append(val)
        return f"done:{val}"

    mem = ConversationBufferMemory()
    model = _mock_model(
        [
            _stream_tc_resp([("c1", "async_task", {"val": "raw"})]),
            {"choices": [{"delta": {"content": "Stream resumed ok"}, "finish_reason": "stop"}]},
        ]
    )
    agent = Agent(model=model, tools=[async_task], memory=mem, callbacks=[events.append])

    paused_chunks = [c async for c in agent.astream("Run stream")]
    assert paused_chunks[-1].finish_reason == "awaiting_approval"
    assert paused_chunks[-1].pending_state is not None
    assert executed == []

    resumed_chunks = [
        c
        async for c in agent.astream_resume(
            paused_chunks[-1].pending_state,
            [
                ApprovalResponse(
                    tool_call_id="c1",
                    decision="edit",
                    modified_arguments={"val": "edited"},
                )
            ],
        )
    ]
    assert "".join(c.delta for c in resumed_chunks) == "Stream resumed ok"
    assert executed == ["edited"]
    assert any(isinstance(e, ToolStartEvent) and e.tool_name == "async_task" for e in events)
    assert len(await mem.get_messages()) == 4

    # Streaming cancel path
    model2 = _mock_model([_stream_tc_resp([("c2", "async_task", {"val": "x"})])])
    agent2 = Agent(model=model2, tools=[async_task])
    p2 = [c async for c in agent2.astream("Cancel me")]
    assert p2[-1].pending_state is not None
    c2_chunks = [
        c
        async for c in agent2.astream_resume(
            p2[-1].pending_state,
            [ApprovalResponse(tool_call_id="c2", decision="cancel")],
        )
    ]
    assert c2_chunks[-1].finish_reason == "cancelled"
    assert executed == ["edited"]
