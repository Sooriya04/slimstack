"""Tests for ConversationBufferMemory."""

from __future__ import annotations

import json

import httpx
import pytest

from slimstack import Model, ModelError
from slimstack.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryMemory,
)
from slimstack.types import Message


@pytest.mark.asyncio
async def test_buffer_memory_add_order_get_and_clear() -> None:
    mem = ConversationBufferMemory()
    assert await mem.get_messages() == []

    m1 = Message(role="user", content="hello")
    m2 = Message(role="assistant", content="hi there")
    m3 = Message(role="user", content="how are you?")

    await mem.add(m1)
    await mem.add(m2)
    await mem.add(m3)

    history = await mem.get_messages()
    assert history == [m1, m2, m3]

    # Mutating returned list must not affect internal storage
    history.pop()
    history.append(Message(role="system", content="injected"))
    assert await mem.get_messages() == [m1, m2, m3]

    await mem.clear()
    assert await mem.get_messages() == []


@pytest.mark.asyncio
async def test_buffer_memory_rejects_non_message() -> None:
    mem = ConversationBufferMemory()
    with pytest.raises(TypeError, match="Message"):
        await mem.add({"role": "user", "content": "hi"})  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_k", [0, -1, True, 1.5, "2"])
def test_window_memory_invalid_k(bad_k: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ConversationBufferWindowMemory(k=bad_k)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_window_memory_eviction_order_copy_and_clear() -> None:
    win = ConversationBufferWindowMemory(k=2)
    assert win.k == 2
    assert await win.get() == []

    m1 = Message(role="user", content="1")
    m2 = Message(role="assistant", content="2")
    m3 = Message(role="user", content="3")

    await win.add(m1)
    await win.add(m2)
    assert await win.get() == [m1, m2]

    await win.add(m3)
    got = await win.get()
    assert got == [m2, m3]

    # Returned list mutation does not affect internal storage
    got.clear()
    assert await win.get() == [m2, m3]

    await win.clear()
    assert await win.get() == []


def test_memory_public_exports() -> None:
    import slimstack
    import slimstack.memory as mem_pkg

    assert slimstack.ConversationBufferMemory is mem_pkg.ConversationBufferMemory
    assert slimstack.ConversationBufferWindowMemory is mem_pkg.ConversationBufferWindowMemory

    buf = slimstack.ConversationBufferMemory()
    win = slimstack.ConversationBufferWindowMemory(k=3)
    assert isinstance(buf, mem_pkg.ConversationBufferMemory)
    assert isinstance(win, mem_pkg.ConversationBufferWindowMemory)
    assert slimstack.ConversationSummaryMemory is mem_pkg.ConversationSummaryMemory


@pytest.mark.asyncio
async def test_summary_memory_updates_clear_and_error_handling() -> None:
    calls: list[str] = []
    fail_next = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fail_next
        if fail_next:
            return httpx.Response(500, text="server error")
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        calls.append(user_msg)
        summary = f"Summary({len(calls)}): {user_msg.splitlines()[-1]}"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": summary}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = Model(model="gpt-4o-mini", api_key="test-key", client=client)
    try:
        mem = ConversationSummaryMemory(model)
        assert await mem.get_summary() == ""

        await mem.add(Message(role="user", content="My name is Sooriya."))
        s1 = await mem.get_summary()
        assert "My name is Sooriya." in s1

        await mem.add(Message(role="assistant", content="Nice to meet you."))
        s2 = await mem.get_summary()
        assert "Current summary:" in calls[-1]
        assert s1 in calls[-1]
        assert "Nice to meet you." in s2

        # ModelError must propagate without corrupting existing summary
        fail_next = True
        with pytest.raises(ModelError):
            await mem.add(Message(role="user", content="This fails"))
        assert await mem.get_summary() == s2

        await mem.clear()
        assert await mem.get_summary() == ""
    finally:
        await model.aclose()


def test_summary_memory_init_and_add_validation() -> None:
    with pytest.raises(TypeError, match="Model"):
        ConversationSummaryMemory("not-a-model")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_summary_memory_edge_cases() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": None}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = Model(model="gpt-4o-mini", api_key="test-key", client=client)
    try:
        with pytest.raises(TypeError, match="summary must be a str"):
            ConversationSummaryMemory(model, summary=123)  # type: ignore[arg-type]

        mem = ConversationSummaryMemory(model, summary="Initial context.")
        assert await mem.get_summary() == "Initial context."

        with pytest.raises(TypeError, match="Message"):
            await mem.add({"role": "user", "content": "bad"})  # type: ignore[arg-type]

        # None content from model handled safely as ""
        await mem.add(Message(role="user", content="hello"))
        assert await mem.get_summary() == ""
    finally:
        await model.aclose()
