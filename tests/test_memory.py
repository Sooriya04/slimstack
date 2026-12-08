"""Tests for ConversationBufferMemory."""

from __future__ import annotations

import pytest

from slimstack.memory import ConversationBufferMemory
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
