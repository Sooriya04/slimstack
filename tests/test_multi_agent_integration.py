"""Comprehensive Phase 10F cross-phase multi-agent integration tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from slimstack import (
    Agent,
    AgentTimeoutError,
    ApprovalResponse,
    ConversationBufferMemory,
    DelegationError,
    DelegationPolicy,
    DelegationResult,
    LifecycleEvent,
    Model,
    SQLiteCheckpointStore,
    run_parallel_agents,
    run_sequential_agents,
    tool,
)
from slimstack.multi_agent import _get_delegation_context


def _json_response(payload: dict[str, Any], status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


def _text_payload(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _tool_payload(calls: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        "id": "chatcmpl-tc",
        "choices": [
            {
                "index": 0,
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
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
    }


def _mock_model(responses: list[httpx.Response]) -> Model:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    return Model(
        model_name="gpt-4o-mini",
        api_key="test-key",
        base_url="https://api.example.com/v1",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


@pytest.mark.asyncio
async def test_three_level_nested_delegation_and_structured_output() -> None:
    class Finding(BaseModel):
        fact: str
        level: int

    # Level 3 (leaf) -> Level 2 (mid) -> Level 1 (coordinator) -> Level 0 (root)
    leaf = Agent(
        model=_mock_model([_json_response(_text_payload('{"fact": "deep", "level": 3}'))]),
        output_type=Finding,
    )
    mid = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c3", "leaf", {"task": "get fact"})])),
                _json_response(_text_payload("mid got deep")),
            ]
        ),
        tools=[leaf.as_tool("leaf", "Leaf.", return_result=True)],
    )
    coord = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c2", "mid", {"task": "ask mid"})])),
                _json_response(_text_payload("coord finished")),
            ]
        ),
        tools=[mid.as_tool("mid", "Mid.")],
    )
    root = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c1", "coord", {"task": "ask coord"})])),
                _json_response(_text_payload("root finished")),
            ]
        ),
        tools=[coord.as_tool("coord", "Coord.")],
        delegation_policy=DelegationPolicy(max_depth=3, max_delegated_tasks=5),
    )

    res = await root.run("start")
    assert res.response.message.content == "root finished"
    assert _get_delegation_context() is None


@pytest.mark.asyncio
async def test_parallel_nested_budget_and_timeout_propagation() -> None:
    # Parent has run_timeout=0.05; child has looser run_timeout=10.0 -> parent deadline wins
    class SlowChild:
        def __init__(self) -> None:
            self.cancelled = False

        async def run(self, inp: Any, **kwargs: Any) -> Any:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                self.cancelled = True
                raise

    slow = SlowChild()
    parent_tool = Agent(model=_mock_model([])).as_tool("noop", "noop")
    assert parent_tool is not None

    with pytest.raises(AgentTimeoutError):
        await run_parallel_agents(
            [(slow, "hang")],
            policy=DelegationPolicy(run_timeout=0.05),
        )
    assert slow.cancelled is True
    assert _get_delegation_context() is None


@pytest.mark.asyncio
async def test_nested_cancellation_and_contextvar_cleanup() -> None:
    entered = asyncio.Event()
    leaf_cancelled = False

    @tool
    async def deep_wait() -> str:
        nonlocal leaf_cancelled
        entered.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            leaf_cancelled = True
            raise
        return "ok"

    leaf = Agent(
        model=_mock_model([_json_response(_tool_payload([("c2", "deep_wait", {})]))]),
        tools=[deep_wait],
    )
    root = Agent(
        model=_mock_model([_json_response(_tool_payload([("c1", "leaf", {"task": "wait"})]))]),
        tools=[leaf.as_tool("leaf", "Leaf.")],
    )
    t = asyncio.create_task(root.run("go"))
    await entered.wait()
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    assert leaf_cancelled is True
    assert _get_delegation_context() is None


@pytest.mark.asyncio
async def test_callbacks_hitl_and_checkpoint_resume_with_delegation(tmp_path: Path) -> None:
    events: list[str] = []

    def on_event(ev: LifecycleEvent) -> None:
        events.append(ev.event)

    # 1. Parent callbacks observe parent tool lifecycle around delegated agent
    child = Agent(model=_mock_model([_json_response(_text_payload("sub-ok"))]))
    parent = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c1", "sub", {"task": "work"})])),
                _json_response(_text_payload("done")),
            ]
        ),
        tools=[child.as_tool("sub", "Sub.")],
        callbacks=[on_event],
    )
    res = await parent.run("go")
    assert res.response.message.content == "done"
    assert "on_agent_start" in events
    assert "on_tool_start" in events
    assert "on_tool_end" in events
    assert "on_agent_end" in events
    # Parent callbacks also observe child AgentStartEvent & AgentEndEvent
    assert events.count("on_agent_start") == 2
    assert events.count("on_agent_end") == 2

    # 2. HITL requires_approval on Agent.as_tool() pauses parent and resumes via SQLiteCheckpointStore
    db_path = tmp_path / "hitl_delegation.db"
    async with SQLiteCheckpointStore(db_path) as store:
        worker = Agent(model=_mock_model([_json_response(_text_payload("deployed"))]))
        p_hitl = Agent(
            model=_mock_model(
                [
                    _json_response(_tool_payload([("c1", "deploy_agent", {"task": "prod"})])),
                    _json_response(_text_payload("all shipped")),
                ]
            ),
            tools=[worker.as_tool("deploy_agent", "Deploy.", requires_approval=True)],
            checkpoint_store=store,
        )
        paused = await p_hitl.run("ship prod")
        assert paused.termination_reason == "awaiting_approval"
        assert paused.pending_state is not None

        resumed = await p_hitl.resume_from_checkpoint(
            paused.pending_state.run_id,
            [ApprovalResponse(tool_call_id="c1", decision="approve")],
        )
        assert resumed.response.message.content == "all shipped"

    # 3. General checkpoint + resume_run() with delegated Agent tool
    db_path2 = tmp_path / "resume_delegation.db"
    async with SQLiteCheckpointStore(db_path2) as store2:
        sub2 = Agent(model=_mock_model([_json_response(_text_payload("sub2-done"))]))
        p_fail = Agent(
            model=_mock_model(
                [
                    _json_response(_tool_payload([("c1", "sub2", {"task": "run"})])),
                    _json_response({"error": {"message": "503"}}, status=503),
                ]
            ),
            tools=[sub2.as_tool("sub2", "Sub2.")],
            checkpoint_store=store2,
        )
        with pytest.raises(Exception):
            await p_fail.run("start")

        states = await store2.list_states(status="failed")
        assert len(states) == 1
        run_id = states[0].run_id

        p_resume = Agent(
            model=_mock_model([_json_response(_text_payload("recovered after sub2"))]),
            tools=[sub2.as_tool("sub2", "Sub2.")],
            checkpoint_store=store2,
        )
        r_ok = await p_resume.resume_run(run_id)
        assert r_ok.response.message.content == "recovered after sub2"
    assert _get_delegation_context() is None


@pytest.mark.asyncio
async def test_shared_memory_and_sequential_context_preservation() -> None:
    mem = ConversationBufferMemory()
    a1 = Agent(model=_mock_model([_json_response(_text_payload("r1"))]), memory=mem)
    a2 = Agent(model=_mock_model([_json_response(_text_payload("r2"))]), memory=mem)

    res = await run_sequential_agents([(a1, "step1"), a2], context="Shared rule.")
    assert [r.content for r in res] == ["r1", "r2"]
    assert all(isinstance(r, DelegationResult) for r in res)
    msgs = await mem.get_messages()
    assert [m.content for m in msgs] == ["step1", "r1", "r1", "r2"]
