"""Tests for Phase 10D: Shared Context & Memory in Multi-Agent Execution."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from slimstack import (
    Agent,
    ConversationBufferMemory,
    MemoryOperationError,
    Model,
    run_parallel_agents,
    run_sequential_agents,
)
from slimstack.context import persist_memory_turn
from slimstack.types.messages import Message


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


def _mock_model(
    responses: list[httpx.Response],
    *,
    seen_requests: list[dict[str, Any]] | None = None,
) -> Model:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if seen_requests is not None:
            seen_requests.append(json.loads(request.read()))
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
async def test_isolated_vs_shared_memory_across_agents() -> None:
    # Isolated by default
    m1 = ConversationBufferMemory()
    m2 = ConversationBufferMemory()
    a1 = Agent(model=_mock_model([_json_response(_text_payload("r1"))]), memory=m1)
    a2 = Agent(model=_mock_model([_json_response(_text_payload("r2"))]), memory=m2)
    await run_parallel_agents([(a1, "q1"), (a2, "q2")])
    assert [m.content for m in await m1.get_messages()] == ["q1", "r1"]
    assert [m.content for m in await m2.get_messages()] == ["q2", "r2"]

    # Explicit shared memory across sequential agents
    shared = ConversationBufferMemory()
    seen_s2: list[dict[str, Any]] = []
    s1 = Agent(model=_mock_model([_json_response(_text_payload("step1"))]), memory=shared)
    s2 = Agent(
        model=_mock_model(
            [_json_response(_text_payload("step2"))],
            seen_requests=seen_s2,
        ),
        memory=shared,
    )
    await run_sequential_agents([(s1, "init"), s2])
    msgs = await shared.get_messages()
    assert [m.content for m in msgs] == ["init", "step1", "step1", "step2"]
    # s2 saw s1's memory before its own turn
    assert any(m["content"] == "init" for m in seen_s2[0]["messages"])


@pytest.mark.asyncio
async def test_concurrent_shared_memory_writes_and_rollback_safety() -> None:
    class SlowFailingMemory:
        def __init__(self) -> None:
            self._messages: list[Message] = []
            self.fail_next = False
            self.first_entered = asyncio.Event()
            self.release_first = asyncio.Event()

        async def get_messages(self) -> list[Message]:
            return list(self._messages)

        async def add(self, msg: Message) -> None:
            if msg.content == "a1":
                self.first_entered.set()
                await self.release_first.wait()
            if msg.content == "fail_here":
                raise RuntimeError("disk err")
            self._messages.append(msg)

    mem = SlowFailingMemory()

    t1 = asyncio.create_task(
        persist_memory_turn(
            mem,
            [Message(role="user", content="a1"), Message(role="assistant", content="a2")],
        )
    )
    await mem.first_entered.wait()
    # Second concurrent writer fails on its 2nd message; must NOT clobber t1's messages
    t2 = asyncio.create_task(
        persist_memory_turn(
            mem,
            [Message(role="user", content="b1"), Message(role="assistant", content="fail_here")],
        )
    )
    await asyncio.sleep(0.01)
    mem.release_first.set()

    await t1
    with pytest.raises(MemoryOperationError):
        await t2

    # t1's messages intact, t2's partial "b1" rolled back atomically
    assert [m.content for m in mem._messages] == ["a1", "a2"]


@pytest.mark.asyncio
async def test_slotted_non_weakref_memory_still_serialized() -> None:
    class SlottedMemory:
        __slots__ = ("_messages", "entered", "release")

        def __init__(self) -> None:
            self._messages: list[Message] = []
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def get_messages(self) -> list[Message]:
            return list(self._messages)

        async def add(self, msg: Message) -> None:
            if msg.content == "s1":
                self.entered.set()
                await self.release.wait()
            if msg.content == "boom":
                raise RuntimeError("fail")
            self._messages.append(msg)

    sm = SlottedMemory()
    t1 = asyncio.create_task(
        persist_memory_turn(
            sm, [Message(role="user", content="s1"), Message(role="assistant", content="s2")]
        )
    )
    await sm.entered.wait()
    t2 = asyncio.create_task(
        persist_memory_turn(
            sm, [Message(role="user", content="b1"), Message(role="assistant", content="boom")]
        )
    )
    await asyncio.sleep(0.01)
    sm.release.set()
    await t1
    with pytest.raises(MemoryOperationError):
        await t2
    assert [m.content for m in sm._messages] == ["s1", "s2"]


@pytest.mark.asyncio
async def test_context_passing_immutability_and_parallel_isolation() -> None:
    caller_ctx_list = [Message(role="system", content="Global rule.")]
    caller_ctx_dict = {"env": "prod", "tenant": "acme"}

    seen_a: list[dict[str, Any]] = []
    seen_b: list[dict[str, Any]] = []
    ag_a = Agent(
        model=_mock_model([_json_response(_text_payload("ok-a"))], seen_requests=seen_a)
    )
    ag_b = Agent(
        model=_mock_model([_json_response(_text_payload("ok-b"))], seen_requests=seen_b)
    )

    res = await run_parallel_agents(
        [
            (ag_a, "task-a", {"slice": "A"}),
            (ag_b, "task-b", "Slice B only"),
        ],
        context=caller_ctx_list,
    )
    assert [r.content for r in res] == ["ok-a", "ok-b"]

    # Caller context was not mutated
    assert len(caller_ctx_list) == 1
    assert caller_ctx_dict == {"env": "prod", "tenant": "acme"}

    # Task A saw global rule + slice A, NOT slice B
    msgs_a = [m["content"] for m in seen_a[0]["messages"]]
    assert "Global rule." in msgs_a
    assert any('"slice": "A"' in c for c in msgs_a)
    assert not any("Slice B only" in c for c in msgs_a)

    # Task B saw global rule + Slice B only, NOT slice A
    msgs_b = [m["content"] for m in seen_b[0]["messages"]]
    assert "Global rule." in msgs_b
    assert "Slice B only" in msgs_b
    assert not any('"slice": "A"' in c for c in msgs_b)

    # Mapping context in as_tool()
    seen_tool: list[dict[str, Any]] = []
    ag_t = Agent(
        model=_mock_model([_json_response(_text_payload("done"))], seen_requests=seen_tool)
    )
    t = ag_t.as_tool("helper", "Help.", context=caller_ctx_dict)
    out = await t.acall_with_kwargs({"task": "check"})
    assert out == "done"
    assert '"tenant": "acme"' in seen_tool[0]["messages"][0]["content"]

    with pytest.raises(TypeError):
        await run_parallel_agents([(ag_a, "hi")], context=123)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_sequential_context_handoff_preserves_structured_output() -> None:
    class Extract(BaseModel):
        items: list[str]

    seen_s2: list[dict[str, Any]] = []
    s1 = Agent(
        model=_mock_model([_json_response(_text_payload('{"items": ["x", "y"]}'))]),
        output_type=Extract,
    )
    s2 = Agent(
        model=_mock_model([_json_response(_text_payload("summarized"))], seen_requests=seen_s2)
    )

    res = await run_sequential_agents(
        [(s1, "extract"), s2],
        context="Always be concise.",
    )
    assert isinstance(res[0].parsed_output, Extract)
    assert res[0].parsed_output.items == ["x", "y"]
    assert res[1].content == "summarized"
    s2_contents = [m["content"] for m in seen_s2[0]["messages"]]
    assert s2_contents[0] == "Always be concise."
    assert json.loads(s2_contents[1]) == {"items": ["x", "y"]}
