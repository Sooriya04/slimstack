"""Deterministic tests for Model.astream() retry integration (Phase 5A.5)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from slimstack import Model, ModelError, RetryPolicy
from slimstack.types import Message, StreamChunk


def _sse_bytes(events: list[dict[str, Any] | str]) -> bytes:
    lines: list[str] = []
    for ev in events:
        if isinstance(ev, str):
            lines.append(f"{ev}\n\n")
        else:
            lines.append(f"data: {json.dumps(ev)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


@pytest.mark.asyncio
async def test_astream_pre_chunk_transient_failures_retry_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    attempts = 0
    closed_streams: list[int] = []

    class PreChunkFailStream(httpx.AsyncByteStream):
        def __init__(self, idx: int) -> None:
            self.idx = idx

        async def __aiter__(self) -> AsyncIterator[bytes]:
            # Internal comment & malformed JSON frame do NOT emit a StreamChunk
            yield b": keep-alive\n\ndata: {bad-json}\n\n"
            raise httpx.ReadTimeout("timed out before first chunk")

        async def aclose(self) -> None:
            closed_streams.append(self.idx)

    class SuccessStream(httpx.AsyncByteStream):
        def __init__(self, idx: int) -> None:
            self.idx = idx

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse_bytes(
                [
                    {"choices": [{"delta": {"content": "Hello "}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}]},
                ]
            )

        async def aclose(self) -> None:
            closed_streams.append(self.idx)

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("conn refused")
        if attempts == 2:
            raise httpx.ConnectTimeout("connect timeout")
        if attempts == 3:
            return httpx.Response(
                429,
                headers={"Retry-After": "3"},
                content=b"rate limited",
            )
        if attempts == 4:
            return httpx.Response(200, stream=PreChunkFailStream(4))
        return httpx.Response(200, stream=SuccessStream(5))

    policy = RetryPolicy(
        max_attempts=5,
        initial_delay=0.5,
        max_delay=10.0,
        backoff_factor=2.0,
        jitter=0.0,
    )
    model = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=policy,
    )
    chunks = [c async for c in model.astream([Message(role="user", content="hi")])]

    assert [c.delta for c in chunks] == ["Hello ", "world"]
    assert all(isinstance(c, StreamChunk) for c in chunks)
    assert attempts == 5
    # attempt 0 -> 0.5, attempt 1 -> 1.0, attempt 2 -> Retry-After 3.0, attempt 3 -> 0.5 * 2^3 = 4.0
    assert sleeps == [0.5, 1.0, 3.0, 4.0]
    assert closed_streams == [4, 5]


@pytest.mark.asyncio
async def test_astream_pre_chunk_exhaustion_and_no_final_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    attempts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="unavailable secret-key-xyz")

    policy = RetryPolicy(max_attempts=3, initial_delay=0.2, max_delay=2.0, jitter=0.0)
    model = Model(
        model_name="gpt-4o",
        api_key="secret-key-xyz",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=policy,
    )
    with pytest.raises(ModelError) as exc_info:
        async for _ in model.astream([Message(role="user", content="hi")]):
            pass

    assert exc_info.value.status_code == 503
    assert "secret-key-xyz" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert attempts == 3
    assert sleeps == [0.2, 0.4]


@pytest.mark.asyncio
async def test_astream_post_chunk_failure_never_retries_or_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # 1. Network error after first chunk -> must NOT retry
    net_attempts = 0
    net_closed = False

    class MidFailStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "part1"}}]}\n\n'
            raise httpx.ReadError("socket reset mid-stream")

        async def aclose(self) -> None:
            nonlocal net_closed
            net_closed = True

    def net_handler(req: httpx.Request) -> httpx.Response:
        nonlocal net_attempts
        net_attempts += 1
        return httpx.Response(200, stream=MidFailStream())

    policy = RetryPolicy(max_attempts=3, initial_delay=0.5, max_delay=5.0, jitter=0.0)
    m1 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(net_handler)),
        retry_policy=policy,
    )
    seen1: list[str] = []
    with pytest.raises(ModelError, match="Network error during streaming"):
        async for chunk in m1.astream([Message(role="user", content="hi")]):
            seen1.append(chunk.delta)

    assert seen1 == ["part1"]
    assert net_attempts == 1
    assert sleeps == []
    assert net_closed is True

    # 2. SSE error event after first chunk -> must NOT retry
    sse_attempts = 0
    sse_closed = False

    class MidSSEErrorStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "first"}}]}\n\n'
            yield b'data: {"error": {"message": "upstream overloaded"}}\n\n'

        async def aclose(self) -> None:
            nonlocal sse_closed
            sse_closed = True

    def sse_handler(req: httpx.Request) -> httpx.Response:
        nonlocal sse_attempts
        sse_attempts += 1
        return httpx.Response(200, stream=MidSSEErrorStream())

    m2 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(sse_handler)),
        retry_policy=policy,
    )
    seen2: list[str] = []
    with pytest.raises(ModelError, match="upstream overloaded"):
        async for chunk in m2.astream([Message(role="user", content="hi")]):
            seen2.append(chunk.delta)

    assert seen2 == ["first"]
    assert sse_attempts == 1
    assert sleeps == []
    assert sse_closed is True


@pytest.mark.asyncio
async def test_astream_policy_none_max_attempts_1_and_custom_statuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # retry_policy=None -> 1 attempt
    c1 = 0

    def h1(req: httpx.Request) -> httpx.Response:
        nonlocal c1
        c1 += 1
        return httpx.Response(503, text="err")

    m1 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(h1)), retry_policy=None)
    with pytest.raises(ModelError):
        async for _ in m1.astream([Message(role="user", content="hi")]):
            pass
    assert c1 == 1

    # max_attempts=1 -> 1 attempt
    c2 = 0

    def h2(req: httpx.Request) -> httpx.Response:
        nonlocal c2
        c2 += 1
        return httpx.Response(503, text="err")

    m2 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(h2)),
        retry_policy=RetryPolicy(max_attempts=1),
    )
    with pytest.raises(ModelError):
        async for _ in m2.astream([Message(role="user", content="hi")]):
            pass
    assert c2 == 1

    # Custom retry_statuses: retries 502, does not retry 429 or 401
    c3 = 0

    def h3(req: httpx.Request) -> httpx.Response:
        nonlocal c3
        c3 += 1
        if c3 == 1:
            return httpx.Response(502, text="bad gw")
        return httpx.Response(429, text="rate limit")

    custom = RetryPolicy(
        max_attempts=3,
        initial_delay=0.1,
        max_delay=1.0,
        jitter=0.0,
        retry_statuses=frozenset({502}),
    )
    m3 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(h3)), retry_policy=custom)
    with pytest.raises(ModelError) as exc_info:
        async for _ in m3.astream([Message(role="user", content="hi")]):
            pass
    assert exc_info.value.status_code == 429
    assert c3 == 2
    assert sleeps == [0.1]


@pytest.mark.asyncio
async def test_astream_cancellation_connect_backoff_and_active_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = RetryPolicy(max_attempts=3, initial_delay=0.5, max_delay=5.0, jitter=0.0)

    # 1. Cancellation during HTTP connection
    conn_started = asyncio.Event()
    conn_attempts = 0

    async def slow_connect(req: httpx.Request) -> httpx.Response:
        nonlocal conn_attempts
        conn_attempts += 1
        conn_started.set()
        await asyncio.Event().wait()
        return httpx.Response(200)

    m1 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(slow_connect)),
        retry_policy=policy,
    )

    async def run1() -> None:
        async for _ in m1.astream([Message(role="user", content="hi")]):
            pass

    t1 = asyncio.create_task(run1())
    await conn_started.wait()
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1
    assert conn_attempts == 1

    # 2. Cancellation during backoff sleep
    sleep_started = asyncio.Event()
    backoff_attempts = 0

    async def blocking_sleep(delay: float) -> None:
        sleep_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(asyncio, "sleep", blocking_sleep)

    def err_handler(req: httpx.Request) -> httpx.Response:
        nonlocal backoff_attempts
        backoff_attempts += 1
        return httpx.Response(503, text="busy")

    m2 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(err_handler)),
        retry_policy=policy,
    )

    async def run2() -> None:
        async for _ in m2.astream([Message(role="user", content="hi")]):
            pass

    t2 = asyncio.create_task(run2())
    await sleep_started.wait()
    t2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t2
    assert backoff_attempts == 1

    # 3. Cancellation during active stream closes response and does not retry
    stream_closed = False
    got_chunk = asyncio.Event()
    active_attempts = 0

    class HangActiveStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "start"}}]}\n\n'
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    def active_handler(req: httpx.Request) -> httpx.Response:
        nonlocal active_attempts
        active_attempts += 1
        return httpx.Response(200, stream=HangActiveStream())

    m3 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(active_handler)),
        retry_policy=policy,
    )

    async def run3() -> None:
        async for _ in m3.astream([Message(role="user", content="hi")]):
            got_chunk.set()

    t3 = asyncio.create_task(run3())
    await got_chunk.wait()
    t3.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t3
    assert stream_closed is True
    assert active_attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 401, 403, 422])
async def test_astream_permanent_http_errors_not_retried(
    status_code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    attempts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, text="permanent")

    policy = RetryPolicy(max_attempts=3, initial_delay=0.1, max_delay=1.0, jitter=0.0)
    m = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=policy,
    )
    with pytest.raises(ModelError) as exc_info:
        async for _ in m.astream([Message(role="user", content="hi")]):
            pass
    assert exc_info.value.status_code == status_code
    assert attempts == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_astream_pre_chunk_sse_error_and_non_transient_request_error_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    policy = RetryPolicy(max_attempts=3, initial_delay=0.1, max_delay=1.0, jitter=0.0)

    # Pre-chunk SSE error event is not retried
    sse_attempts = 0

    def sse_err_handler(req: httpx.Request) -> httpx.Response:
        nonlocal sse_attempts
        sse_attempts += 1
        return httpx.Response(200, content=_sse_bytes([{"error": {"message": "bad request"}}]))

    m1 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(sse_err_handler)),
        retry_policy=policy,
    )
    with pytest.raises(ModelError, match="bad request"):
        async for _ in m1.astream([Message(role="user", content="hi")]):
            pass
    assert sse_attempts == 1
    assert sleeps == []

    # Non-transient RequestError (UnsupportedProtocol) is not retried
    proto_attempts = 0

    def proto_handler(req: httpx.Request) -> httpx.Response:
        nonlocal proto_attempts
        proto_attempts += 1
        raise httpx.UnsupportedProtocol("bad scheme")

    m2 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(proto_handler)),
        retry_policy=policy,
    )
    with pytest.raises(ModelError, match="Network error during streaming"):
        async for _ in m2.astream([Message(role="user", content="hi")]):
            pass
    assert proto_attempts == 1
    assert sleeps == []
