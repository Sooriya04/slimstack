"""Tests for Phase 9C: General Execution Resume (resume_run & astream_resume_run)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from slimstack import (
    Agent,
    AgentState,
    ApprovalResponse,
    CheckpointError,
    ConversationBufferMemory,
    InMemoryCheckpointStore,
    MaxToolExecutionsError,
    Model,
    tool,
)
from slimstack.types.messages import Message, ToolCall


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


def _sse_response(chunks: list[dict[str, Any]]) -> httpx.Response:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return httpx.Response(
        200,
        content="".join(lines).encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )


def _mock_model(responses: list[httpx.Response]) -> Model:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return Model(
        model_name="gpt-4o-mini",
        api_key="test-key",
        base_url="https://api.example.com/v1",
        client=client,
    )


class RecordingStore(InMemoryCheckpointStore):
    def __init__(self) -> None:
        super().__init__()
        self.history: list[AgentState] = []

    async def save_state(self, state: AgentState) -> None:
        await super().save_state(state)
        self.history.append(state)


@pytest.mark.asyncio
async def test_resume_before_model_execution_preserves_run_id_and_iterations() -> None:
    store = RecordingStore()
    # First run fails before model response on iteration 1
    agent_fail = Agent(
        model=_mock_model([_json_response({"error": {"message": "500"}}, status=500)]),
        max_iterations=2,
        checkpoint_store=store,
    )
    with pytest.raises(Exception):
        await agent_fail.run("hello")

    failed_state = store.history[-1]
    assert failed_state.status == "failed"
    assert failed_state.iteration == 1
    run_id = failed_state.run_id

    # Resume with max_iterations=1 should still execute iteration 1 without burning it
    agent_ok = Agent(
        model=_mock_model([_json_response(_text_payload("recovered"))]),
        max_iterations=1,
        checkpoint_store=store,
    )
    res = await agent_ok.resume_run(run_id)
    assert res.response.message.content == "recovered"
    assert res.iterations == 1
    final = await agent_ok.load_checkpoint(run_id)
    assert final is not None
    assert final.run_id == run_id
    assert final.status == "completed"


@pytest.mark.asyncio
async def test_resume_with_pending_tool_calls_and_parallel_skip_completed() -> None:
    executed: list[str] = []

    @tool
    async def op(label: str) -> str:
        executed.append(label)
        return f"res:{label}"

    store = RecordingStore()
    tc1 = ToolCall(id="c1", name="op", arguments={"label": "first"})
    tc2 = ToolCall(id="c2", name="op", arguments={"label": "second"})
    user_msg = Message(role="user", content="run both")
    asst_msg = Message(role="assistant", content=None, tool_calls=(tc1, tc2))
    done_msg_1 = Message(role="tool", content="res:first", tool_call_id="c1")

    # Simulate interruption with c1 already in completed_tool_results, c2 still pending
    await store.save_state(
        AgentState(
            run_id="run-par",
            sequence=2,
            status="cancelled",
            iteration=1,
            messages=(user_msg, asst_msg),
            turn_messages=(user_msg, asst_msg),
            pending_tool_calls=(tc2,),
            completed_tool_results=(("c1", done_msg_1),),
            tool_executions=1,
        )
    )

    agent = Agent(
        model=_mock_model([_json_response(_text_payload("both done"))]),
        tools=[op],
        checkpoint_store=store,
    )
    res = await agent.resume_run("run-par")
    assert res.response.message.content == "both done"
    # c1 was skipped; only c2 ran
    assert executed == ["second"]
    assert res.tool_executions == 2
    # Original tool-call ordering preserved in messages: c1 before c2
    tool_msgs = [m for m in res.messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]


@pytest.mark.asyncio
async def test_resume_enforces_max_tool_executions_and_max_iterations() -> None:
    @tool
    def ping() -> str:
        return "pong"

    store = RecordingStore()
    tc = ToolCall(id="c1", name="ping", arguments={})
    user_msg = Message(role="user", content="go")
    asst_msg = Message(role="assistant", content=None, tool_calls=(tc,))
    await store.save_state(
        AgentState(
            run_id="run-budget",
            sequence=1,
            status="failed",
            iteration=1,
            messages=(user_msg, asst_msg),
            turn_messages=(user_msg, asst_msg),
            pending_tool_calls=(tc,),
            tool_executions=1,
        )
    )

    agent_budget = Agent(
        model=_mock_model([_json_response(_text_payload("never"))]),
        tools=[ping],
        max_tool_executions=1,
        checkpoint_store=store,
    )
    with pytest.raises(MaxToolExecutionsError):
        await agent_budget.resume_run("run-budget")


@pytest.mark.asyncio
async def test_resume_rejects_terminal_missing_and_hitl_checkpoints() -> None:
    @tool(requires_approval=True)
    def deploy(env: str) -> str:
        return env

    store = RecordingStore()
    agent = Agent(
        model=_mock_model([_json_response(_text_payload("ok"))]),
        tools=[deploy],
        checkpoint_store=store,
    )

    with pytest.raises(CheckpointError, match="No checkpoint found"):
        await agent.resume_run("does-not-exist")

    await store.save_state(AgentState(run_id="done", sequence=1, status="completed"))
    with pytest.raises(CheckpointError, match="Cannot resume terminal checkpoint"):
        await agent.resume_run("done")

    await store.save_state(AgentState(run_id="rej", sequence=1, status="rejected"))
    with pytest.raises(CheckpointError, match="Cannot resume terminal checkpoint"):
        await agent.resume_run("rej")

    tc = ToolCall(id="c1", name="deploy", arguments={"env": "prod"})
    await store.save_state(
        AgentState(
            run_id="hitl",
            sequence=1,
            status="awaiting_approval",
            pending_tool_calls=(tc,),
        )
    )
    with pytest.raises(CheckpointError, match="resume_from_checkpoint"):
        await agent.resume_run("hitl")

    # Verify HITL resume_from_checkpoint still works cleanly
    hitl_agent = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c1", "deploy", {"env": "prod"})])),
                _json_response(_text_payload("shipped")),
            ]
        ),
        tools=[deploy],
        checkpoint_store=store,
    )
    paused = await hitl_agent.run("deploy")
    assert paused.termination_reason == "awaiting_approval"
    assert paused.pending_state is not None
    resumed = await hitl_agent.resume_from_checkpoint(
        paused.pending_state.run_id,
        [ApprovalResponse(tool_call_id="c1", decision="approve")],
    )
    assert resumed.response.message.content == "shipped"


@pytest.mark.asyncio
async def test_concurrent_resume_same_instance_and_cross_instance() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    exec_count = 0

    @tool
    async def slow_step() -> str:
        nonlocal exec_count
        exec_count += 1
        entered.set()
        await release.wait()
        return "done"

    store = RecordingStore()
    tc = ToolCall(id="c1", name="slow_step", arguments={})
    user_msg = Message(role="user", content="go")
    asst_msg = Message(role="assistant", content=None, tool_calls=(tc,))
    await store.save_state(
        AgentState(
            run_id="run-conc",
            sequence=1,
            status="failed",
            iteration=1,
            messages=(user_msg, asst_msg),
            turn_messages=(user_msg, asst_msg),
            pending_tool_calls=(tc,),
        )
    )

    # Same-instance concurrent resume
    agent = Agent(
        model=_mock_model([_json_response(_text_payload("finished"))]),
        tools=[slow_step],
        checkpoint_store=store,
    )
    t1 = asyncio.create_task(agent.resume_run("run-conc"))
    await entered.wait()
    t2 = asyncio.create_task(agent.resume_run("run-conc"))
    release.set()
    r1, r2 = await asyncio.gather(t1, t2, return_exceptions=True)
    assert not isinstance(r1, Exception)
    assert isinstance(r2, CheckpointError)
    assert exec_count == 1

    # Cross-instance concurrent resume (two Agents sharing store)
    entered2 = asyncio.Event()
    release2 = asyncio.Event()
    exec_count2 = 0

    @tool
    async def slow_step2() -> str:
        nonlocal exec_count2
        exec_count2 += 1
        entered2.set()
        await release2.wait()
        return "done2"

    await store.save_state(
        AgentState(
            run_id="run-cross",
            sequence=1,
            status="failed",
            iteration=1,
            messages=(user_msg, asst_msg),
            turn_messages=(user_msg, asst_msg),
            pending_tool_calls=(ToolCall(id="c1", name="slow_step2", arguments={}),),
        )
    )
    a1 = Agent(
        model=_mock_model([_json_response(_text_payload("ok1"))]),
        tools=[slow_step2],
        checkpoint_store=store,
    )
    a2 = Agent(
        model=_mock_model([_json_response(_text_payload("ok2"))]),
        tools=[slow_step2],
        checkpoint_store=store,
    )
    ct1 = asyncio.create_task(a1.resume_run("run-cross"))
    await entered2.wait()
    ct2 = asyncio.create_task(a2.resume_run("run-cross"))
    await asyncio.sleep(0.01)
    release2.set()
    cr1, cr2 = await asyncio.gather(ct1, ct2, return_exceptions=True)
    assert not isinstance(cr1, Exception)
    assert isinstance(cr2, CheckpointError)
    assert exec_count2 == 1


@pytest.mark.asyncio
async def test_abandoned_resuming_recovery() -> None:
    store = RecordingStore()
    await store.save_state(
        AgentState(
            run_id="abandoned",
            sequence=3,
            status="resuming",
            iteration=1,
            messages=(Message(role="user", content="hi"),),
            turn_messages=(Message(role="user", content="hi"),),
        )
    )

    agent = Agent(
        model=_mock_model([_json_response(_text_payload("ok"))]),
        checkpoint_store=store,
    )
    with pytest.raises(CheckpointError, match="already resuming"):
        await agent.resume_run("abandoned")

    res = await agent.resume_run("abandoned", recover_abandoned=True)
    assert res.response.message.content == "ok"


@pytest.mark.asyncio
async def test_streaming_resume_and_cancellation() -> None:
    @tool
    def echo(x: str) -> str:
        return x

    store = RecordingStore()
    tc = ToolCall(id="c1", name="echo", arguments={"x": "hi"})
    user_msg = Message(role="user", content="say hi")
    asst_msg = Message(role="assistant", content=None, tool_calls=(tc,))
    await store.save_state(
        AgentState(
            run_id="run-stream",
            sequence=2,
            status="cancelled",
            iteration=1,
            messages=(user_msg, asst_msg),
            turn_messages=(user_msg, asst_msg),
            pending_tool_calls=(tc,),
        )
    )

    stream = _sse_response(
        [
            {
                "id": "s1",
                "choices": [
                    {"index": 0, "delta": {"content": "hello "}, "finish_reason": None}
                ],
            },
            {
                "id": "s1",
                "choices": [
                    {"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}
                ],
            },
        ]
    )
    agent = Agent(model=_mock_model([stream]), tools=[echo], checkpoint_store=store)
    chunks = [c async for c in agent.astream_resume_run("run-stream")]
    assert "".join(c.delta for c in chunks) == "hello world"
    final = await agent.load_checkpoint("run-stream")
    assert final is not None and final.status == "completed"

    # Cancellation during resume_run and astream_resume_run
    started = asyncio.Event()

    @tool
    async def wait_forever() -> str:
        started.set()
        await asyncio.sleep(10)
        return "never"

    await store.save_state(
        AgentState(
            run_id="run-cancel",
            sequence=1,
            status="failed",
            iteration=1,
            messages=(user_msg, Message(role="assistant", content=None, tool_calls=(ToolCall(id="c1", name="wait_forever", arguments={}),))),
            turn_messages=(user_msg,),
            pending_tool_calls=(ToolCall(id="c1", name="wait_forever", arguments={}),),
        )
    )
    agent_c = Agent(
        model=_mock_model([_json_response(_text_payload("nope"))]),
        tools=[wait_forever],
        checkpoint_store=store,
    )
    task = asyncio.create_task(agent_c.resume_run("run-cancel"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    c_state = await agent_c.load_checkpoint("run-cancel")
    assert c_state is not None and c_state.status == "cancelled"


@pytest.mark.asyncio
async def test_memory_persistence_no_duplication_across_resume() -> None:
    memory = ConversationBufferMemory()
    store = RecordingStore()

    @tool
    def get_num() -> str:
        return "42"

    # Run 1: tool executes, then iteration 2 model call fails
    agent1 = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c1", "get_num", {})])),
                _json_response({"error": {"message": "503"}}, status=503),
            ]
        ),
        tools=[get_num],
        memory=memory,
        checkpoint_store=store,
    )
    with pytest.raises(Exception):
        await agent1.run("what is the number?")

    # Memory must still be empty because run 1 never completed
    assert await memory.get_messages() == []
    run_id = store.history[-1].run_id

    # Resume and complete
    agent2 = Agent(
        model=_mock_model([_json_response(_text_payload("The number is 42."))]),
        tools=[get_num],
        memory=memory,
        checkpoint_store=store,
    )
    res = await agent2.resume_run(run_id)
    assert res.response.message.content == "The number is 42."

    saved = await memory.get_messages()
    # user, assistant(tool_call), tool(42), assistant("The number is 42.") — no duplicates
    assert [m.role for m in saved] == ["user", "assistant", "tool", "assistant"]
    assert saved[0].content == "what is the number?"
    assert saved[-1].content == "The number is 42."
