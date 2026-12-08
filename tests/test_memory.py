"""Tests for ConversationBufferMemory."""

from __future__ import annotations

import pytest

from slimstack.memory import ConversationBufferMemory, ConversationBufferWindowMemory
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
