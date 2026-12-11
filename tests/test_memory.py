"""Tests for ConversationBufferMemory."""

from __future__ import annotations

import json

import httpx
import pytest

from slimstack import Model, ModelError
from slimstack.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryBufferMemory,
    ConversationSummaryMemory,
    ConversationTokenBufferMemory,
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


@pytest.mark.asyncio
async def test_summary_buffer_memory_lifecycle_eviction_and_errors() -> None:
    import slimstack
    import slimstack.memory as mem_pkg

    assert slimstack.ConversationSummaryBufferMemory is mem_pkg.ConversationSummaryBufferMemory

    prompts: list[str] = []
    fail_next = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fail_next
        if fail_next:
            return httpx.Response(500, text="boom")
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        prompts.append(user_msg)
        summary = f"S{len(prompts)}({user_msg.splitlines()[-1]})"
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
        # Invalid configuration
        with pytest.raises(TypeError, match="Model"):
            ConversationSummaryBufferMemory("bad")  # type: ignore[arg-type]
        for bad_limit in (0, -5, True, 1.5):
            with pytest.raises(ValueError, match="max_token_limit"):
                ConversationSummaryBufferMemory(model, max_token_limit=bad_limit)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="summary must be a str"):
            ConversationSummaryBufferMemory(model, summary=123)  # type: ignore[arg-type]

        # estimate_message_tokens: m1 ("user aaaa") -> 7, m2 ("assistant bbbb") -> 8
        mem = ConversationSummaryBufferMemory(model, max_token_limit=15)
        assert mem.max_token_limit == 15
        assert await mem.get_messages() == []
        assert await mem.get_summary() == ""

        with pytest.raises(TypeError, match="Message"):
            await mem.add({"role": "user", "content": "bad"})  # type: ignore[arg-type]

        m1 = Message(role="user", content="aaaa")
        m2 = Message(role="assistant", content="bbbb")
        m3 = Message(role="user", content="cccc")
        m4 = Message(role="assistant", content="dddd")

        # Below limit: no summarization yet
        await mem.add(m1)
        await mem.add(m2)
        assert len(prompts) == 0
        assert await mem.get_messages() == [m1, m2]

        # Exceeds limit: m1 evicted & summarized, m2+m3 remain in buffer
        await mem.add(m3)
        assert len(prompts) == 1
        s1 = await mem.get_summary()
        assert "user: aaaa" in s1
        msgs = await mem.get_messages()
        assert msgs[0].role == "system"
        assert s1 in (msgs[0].content or "")
        assert msgs[1:] == [m2, m3]

        # Second cycle: preserves existing summary S1 when summarizing m2
        await mem.add(m4)
        assert len(prompts) == 2
        assert "Current summary:" in prompts[-1]
        assert s1 in prompts[-1]
        assert (await mem.get_messages())[1:] == [m3, m4]

        # ModelError leaves summary and buffer intact
        prev_summary = await mem.get_summary()
        prev_msgs = await mem.get_messages()
        fail_next = True
        with pytest.raises(ModelError):
            await mem.add(Message(role="user", content="eeee"))
        assert await mem.get_summary() == prev_summary
        assert await mem.get_messages() == prev_msgs

        await mem.clear()
        assert await mem.get_summary() == ""
        assert await mem.get_messages() == []
    finally:
        await model.aclose()


@pytest.mark.asyncio
async def test_summary_buffer_memory_boundaries_and_copy_isolation() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"sum-{calls}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = Model(model="gpt-4o-mini", api_key="test-key", client=client)
    try:
        # estimate_message_tokens("user hi") -> 4 + 2 == 6 tokens
        mem = ConversationSummaryBufferMemory(model, max_token_limit=6)
        m1 = Message(role="user", content="hi")
        await mem.add(m1)
        assert calls == 0
        got = await mem.get_messages()
        assert got == [m1]

        # Returned list mutation must not affect internal storage
        got.clear()
        assert await mem.get_messages() == [m1]

        # Oversized single message (> 2 tokens) triggers eviction of all buffered messages
        m_big = Message(role="user", content="1234567890")
        await mem.add(m_big)
        assert calls == 1
        assert await mem.get_summary() == "sum-1"
        msgs = await mem.get_messages()
        assert len(msgs) == 1 and msgs[0].role == "system"
    finally:
        await model.aclose()


@pytest.mark.parametrize("bad_limit", [0, -1, True, 1.5, "10"])
def test_token_buffer_memory_invalid_limit(bad_limit: object) -> None:
    with pytest.raises(ValueError, match="max_token_limit"):
        ConversationTokenBufferMemory(max_token_limit=bad_limit)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_token_buffer_memory_eviction_order_clear_and_failures() -> None:
    import slimstack
    import slimstack.memory as mem_pkg

    assert slimstack.ConversationTokenBufferMemory is mem_pkg.ConversationTokenBufferMemory

    # estimate_message_tokens: m1 -> 7, m2 -> 8
    mem = ConversationTokenBufferMemory(max_token_limit=15)
    assert mem.max_token_limit == 15
    assert await mem.get() == []

    with pytest.raises(TypeError, match="Message"):
        await mem.add({"role": "user", "content": "bad"})  # type: ignore[arg-type]

    m1 = Message(role="user", content="aaaa")       # 3 tokens
    m2 = Message(role="assistant", content="bbbb")  # 4 tokens
    m3 = Message(role="user", content="cccc")       # 3 tokens

    await mem.add(m1)
    await mem.add(m2)
    got = await mem.get()
    assert got == [m1, m2]

    # Copy isolation
    got.clear()
    assert await mem.get() == [m1, m2]

    # Exceeds limit (3 + 4 + 3 = 10 > 7) -> evicts m1, keeps [m2, m3] (7 <= 7)
    await mem.add(m3)
    assert await mem.get() == [m2, m3]

    # Single message exceeding limit -> buffer becomes empty
    m_huge = Message(role="user", content="x" * 100)
    await mem.add(m_huge)
    assert await mem.get() == []

    await mem.add(m1)
    await mem.clear()
    assert await mem.get() == []

    # Token-counting failure leaves buffer intact
    def broken_counter(msg: Message) -> int:
        if msg.content == "fail":
            raise RuntimeError("tokenizer error")
        return 2

    mem_custom = ConversationTokenBufferMemory(max_token_limit=10, token_counter=broken_counter)
    await mem_custom.add(m1)
    with pytest.raises(RuntimeError, match="tokenizer error"):
        await mem_custom.add(Message(role="user", content="fail"))
    assert await mem_custom.get() == [m1]

    mem_bad_val = ConversationTokenBufferMemory(max_token_limit=10, token_counter=lambda _: -1)
    with pytest.raises(ValueError, match="non-negative integer"):
        await mem_bad_val.add(m1)

    with pytest.raises(TypeError, match="callable"):
        ConversationTokenBufferMemory(max_token_limit=10, token_counter="bad")  # type: ignore[arg-type]

    mem_bool_val = ConversationTokenBufferMemory(max_token_limit=10, token_counter=lambda _: True)
    with pytest.raises(ValueError, match="non-negative integer"):
        await mem_bool_val.add(m1)

    # Exact single-message boundary is retained
    mem_exact = ConversationTokenBufferMemory(max_token_limit=7)
    await mem_exact.add(m1)  # 7 tokens == 7
    assert await mem_exact.get() == [m1]


@pytest.mark.asyncio
async def test_memory_counts_tool_calls_and_tool_call_id_tokens() -> None:
    """Both token-bounded memories must account for tool_calls and tool_call_id."""
    from slimstack.tokens import estimate_message_tokens
    from slimstack.types.messages import ToolCall

    plain = Message(role="user", content="hi")
    with_tools = Message(
        role="assistant",
        content=None,
        tool_calls=(
            ToolCall(
                id="call_abc",
                name="search_docs",
                arguments={"query": "slimstack token budget accounting", "limit": 10},
            ),
        ),
    )
    tool_resp = Message(role="tool", content="done", tool_call_id="call_abc_long_id")

    # ConversationTokenBufferMemory evicts plain when with_tools pushes total over limit
    tbuf_limit = estimate_message_tokens(with_tools)
    assert tbuf_limit > estimate_message_tokens(plain)
    tbuf = ConversationTokenBufferMemory(max_token_limit=tbuf_limit)
    await tbuf.add(plain)
    await tbuf.add(with_tools)
    assert await tbuf.get() == [with_tools]

    # ConversationSummaryBufferMemory evicts plain + summarizes when tool_calls/tool_call_id exceed limit
    summary_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal summary_calls
        summary_calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "sum"}}]},
        )

    model = Model(
        model="gpt-4o-mini",
        api_key="test-key",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        sbuf = ConversationSummaryBufferMemory(
            model,
            max_token_limit=estimate_message_tokens(tool_resp),
        )
        await sbuf.add(plain)
        assert summary_calls == 0
        await sbuf.add(tool_resp)
        assert summary_calls == 1
        msgs = await sbuf.get_messages()
        assert msgs[0].role == "system"
        assert msgs[1:] == [tool_resp]
    finally:
        await model.aclose()


@pytest.mark.asyncio
async def test_token_buffer_memory_caches_token_counts() -> None:
    """token_counter must be called once per added message, not recounted on retained items."""
    calls = 0

    def counting_fn(msg: Message) -> int:
        nonlocal calls
        calls += 1
        return 4

    mem = ConversationTokenBufferMemory(max_token_limit=10, token_counter=counting_fn)
    for i in range(5):
        await mem.add(Message(role="user", content=f"msg-{i}"))

    assert calls == 5
    assert [m.content for m in await mem.get()] == ["msg-3", "msg-4"]

    await mem.clear()
    await mem.add(Message(role="user", content="after-clear"))
    assert calls == 6
    assert [m.content for m in await mem.get()] == ["after-clear"]
