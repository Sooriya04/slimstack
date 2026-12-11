"""Deterministic tests for Model.agenerate() retry integration (Phase 5A.4)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from slimstack import Agent, ConversationBufferMemory, Model, ModelError, RetryPolicy, tool
from slimstack.types import Message


def _ok_payload(content: str = "ok") -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }


@pytest.mark.asyncio
async def test_agenerate_first_attempt_and_transient_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # 1. First attempt succeeds -> no sleep
    attempts = 0

    def ok_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(200, json=_ok_payload("immediate"))

    policy = RetryPolicy(max_attempts=3, initial_delay=0.5, max_delay=5.0, backoff_factor=2.0, jitter=0.0)
    m1 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)), retry_policy=policy)
    res1 = await m1.agenerate([Message(role="user", content="hi")])
    assert res1.message.content == "immediate"
    assert attempts == 1
    assert sleeps == []

    # 2. Multiple transient failures (ConnectError, ReadTimeout, 503) followed by success
    attempts2 = 0

    def flaky_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts2
        attempts2 += 1
        if attempts2 == 1:
            raise httpx.ConnectError("conn refused")
        if attempts2 == 2:
            raise httpx.ReadTimeout("read timed out")
        if attempts2 == 3:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json=_ok_payload("recovered"))

    policy4 = RetryPolicy(max_attempts=4, initial_delay=0.5, max_delay=10.0, backoff_factor=2.0, jitter=0.0)
    m2 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(flaky_handler)), retry_policy=policy4)
    res2 = await m2.agenerate([Message(role="user", content="hi")])
    assert res2.message.content == "recovered"
    assert attempts2 == 4
    assert sleeps == [0.5, 1.0, 2.0]


@pytest.mark.asyncio
async def test_agenerate_retry_exhaustion_preserves_status_and_redacts(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # 1. Exhausted retryable HTTP status
    attempts = 0

    def err_503(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="upstream failed with secret-key-123")

    policy = RetryPolicy(max_attempts=3, initial_delay=0.25, max_delay=2.0, backoff_factor=2.0, jitter=0.0)
    m = Model(
        model_name="gpt-4o",
        api_key="secret-key-123",
        client=httpx.AsyncClient(transport=httpx.MockTransport(err_503)),
        retry_policy=policy,
    )
    with pytest.raises(ModelError) as exc_info:
        await m.agenerate([Message(role="user", content="hi")])
    assert exc_info.value.status_code == 503
    assert "secret-key-123" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert attempts == 3
    assert sleeps == [0.25, 0.5]  # no sleep after final attempt

    # 2. Exhausted transient network error
    sleeps.clear()
    net_attempts = 0

    def timeout_handler(req: httpx.Request) -> httpx.Response:
        nonlocal net_attempts
        net_attempts += 1
        raise httpx.ConnectTimeout("timed out")

    m_net = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)),
        retry_policy=policy,
    )
    with pytest.raises(ModelError) as net_exc:
        await m_net.agenerate([Message(role="user", content="hi")])
    assert net_exc.value.status_code is None
    assert "Network error communicating with" in str(net_exc.value)
    assert net_attempts == 3
    assert sleeps == [0.25, 0.5]


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
async def test_agenerate_permanent_http_errors_not_retried(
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
        return httpx.Response(status_code, text="permanent error")

    policy = RetryPolicy(max_attempts=4, initial_delay=0.5, max_delay=5.0, jitter=0.0)
    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), retry_policy=policy)
    with pytest.raises(ModelError) as exc_info:
        await m.agenerate([Message(role="user", content="hi")])
    assert exc_info.value.status_code == status_code
    assert attempts == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_agenerate_malformed_json_and_invalid_payload_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    policy = RetryPolicy(max_attempts=3, initial_delay=0.5, max_delay=5.0, jitter=0.0)

    # Malformed JSON
    attempts_json = 0

    def bad_json(req: httpx.Request) -> httpx.Response:
        nonlocal attempts_json
        attempts_json += 1
        return httpx.Response(200, text="<html>bad</html>")

    m1 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(bad_json)), retry_policy=policy)
    with pytest.raises(ModelError, match="Failed to parse JSON"):
        await m1.agenerate([Message(role="user", content="hi")])
    assert attempts_json == 1
    assert sleeps == []

    # Invalid provider response structure
    attempts_struct = 0

    def bad_struct(req: httpx.Request) -> httpx.Response:
        nonlocal attempts_struct
        attempts_struct += 1
        return httpx.Response(200, json={"choices": []})

    m2 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(bad_struct)), retry_policy=policy)
    with pytest.raises(ModelError, match="no choices"):
        await m2.agenerate([Message(role="user", content="hi")])
    assert attempts_struct == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_agenerate_policy_none_max_attempts_1_and_custom_statuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    def make_503_counter() -> tuple[Any, list[int]]:
        count = [0]

        def handler(req: httpx.Request) -> httpx.Response:
            count[0] += 1
            return httpx.Response(503, text="busy")

        return handler, count

    # retry_policy=None -> 1 attempt
    h1, c1 = make_503_counter()
    m1 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(h1)), retry_policy=None)
    with pytest.raises(ModelError):
        await m1.agenerate([Message(role="user", content="hi")])
    assert c1[0] == 1

    # max_attempts=1 -> 1 attempt
    h2, c2 = make_503_counter()
    m2 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(h2)),
        retry_policy=RetryPolicy(max_attempts=1),
    )
    with pytest.raises(ModelError):
        await m2.agenerate([Message(role="user", content="hi")])
    assert c2[0] == 1

    # Custom retry_statuses: retries 502, skips 429
    custom_policy = RetryPolicy(
        max_attempts=3,
        initial_delay=0.1,
        max_delay=1.0,
        jitter=0.0,
        retry_statuses=frozenset({502}),
    )
    attempts_502 = 0

    def h_502(req: httpx.Request) -> httpx.Response:
        nonlocal attempts_502
        attempts_502 += 1
        if attempts_502 < 3:
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, json=_ok_payload("ok_502"))

    m3 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(h_502)), retry_policy=custom_policy)
    assert (await m3.agenerate([Message(role="user", content="hi")])).message.content == "ok_502"
    assert attempts_502 == 3

    attempts_429 = 0

    def h_429(req: httpx.Request) -> httpx.Response:
        nonlocal attempts_429
        attempts_429 += 1
        return httpx.Response(429, text="rate limited")

    m4 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(h_429)), retry_policy=custom_policy)
    with pytest.raises(ModelError) as exc_429:
        await m4.agenerate([Message(role="user", content="hi")])
    assert exc_429.value.status_code == 429
    assert attempts_429 == 1


@pytest.mark.asyncio
async def test_agenerate_retry_after_header_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    attempts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "4"}, text="slow down")
        if attempts == 2:
            return httpx.Response(429, headers={"Retry-After": "999"}, text="still busy")
        if attempts == 3:
            return httpx.Response(429, headers={"Retry-After": "invalid"}, text="bad header")
        return httpx.Response(200, json=_ok_payload("finally"))

    policy = RetryPolicy(
        max_attempts=4,
        initial_delay=0.5,
        max_delay=10.0,
        backoff_factor=2.0,
        jitter=0.0,
        respect_retry_after=True,
    )
    m = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), retry_policy=policy)
    res = await m.agenerate([Message(role="user", content="hi")])
    assert res.message.content == "finally"
    # attempt 0 -> Retry-After 4.0; attempt 1 -> capped at max_delay 10.0; attempt 2 -> fallback 0.5 * 2^2 = 2.0
    assert sleeps == [4.0, 10.0, 2.0]


@pytest.mark.asyncio
async def test_agenerate_cancellation_during_request_and_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Cancellation during HTTP request
    req_started = asyncio.Event()
    req_attempts = 0

    async def slow_handler(req: httpx.Request) -> httpx.Response:
        nonlocal req_attempts
        req_attempts += 1
        req_started.set()
        await asyncio.sleep(10)
        return httpx.Response(200, json=_ok_payload())

    policy = RetryPolicy(max_attempts=3, initial_delay=0.5, max_delay=5.0, jitter=0.0)
    m1 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)), retry_policy=policy)
    t1 = asyncio.create_task(m1.agenerate([Message(role="user", content="hi")]))
    await req_started.wait()
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1
    assert req_attempts == 1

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

    m2 = Model(model_name="gpt-4o", client=httpx.AsyncClient(transport=httpx.MockTransport(err_handler)), retry_policy=policy)
    t2 = asyncio.create_task(m2.agenerate([Message(role="user", content="hi")]))
    await sleep_started.wait()
    t2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t2
    assert backoff_attempts == 1


@pytest.mark.asyncio
async def test_agent_run_benefits_from_model_retry_without_reexecuting_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    tool_exec_count = 0

    @tool
    async def fetch_data(key: str) -> str:
        nonlocal tool_exec_count
        tool_exec_count += 1
        return f"data:{key}"

    model_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal model_calls
        model_calls += 1
        if model_calls == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "fetch_data", "arguments": json.dumps({"key": "abc"})},
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        if model_calls == 2:
            return httpx.Response(503, text="transient error on turn 2")
        return httpx.Response(200, json=_ok_payload("final answer"))

    policy = RetryPolicy(max_attempts=3, initial_delay=0.2, max_delay=2.0, jitter=0.0)
    memory = ConversationBufferMemory()
    model = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_policy=policy,
    )
    agent = Agent(model=model, tools=[fetch_data], memory=memory)

    result = await agent.run("Get abc")
    assert result.content == "final answer"
    assert result.iterations == 2
    assert tool_exec_count == 1  # tool never re-executed on model retry
    assert model_calls == 3
    assert sleeps == [0.2]

    stored = await memory.get_messages()
    assert [m.role for m in stored] == ["user", "assistant", "tool", "assistant"]


@pytest.mark.asyncio
async def test_agenerate_non_transient_request_error_and_response_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # Non-transient RequestError (UnsupportedProtocol) is not retried
    attempts = 0

    def bad_proto(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.UnsupportedProtocol("unsupported scheme")

    policy = RetryPolicy(max_attempts=3, initial_delay=0.1, max_delay=1.0, jitter=0.0)
    m1 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(bad_proto)),
        retry_policy=policy,
    )
    with pytest.raises(ModelError, match="Network error communicating with"):
        await m1.agenerate([Message(role="user", content="hi")])
    assert attempts == 1
    assert sleeps == []

    # Failed 503 response is closed before retrying
    closed_flags: list[bool] = []
    attempt_num = 0

    class TrackedStream(httpx.AsyncByteStream):
        def __init__(self, body: bytes) -> None:
            self._body = body

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield self._body

        async def aclose(self) -> None:
            closed_flags.append(True)

    def tracked_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempt_num
        attempt_num += 1
        if attempt_num == 1:
            return httpx.Response(503, stream=TrackedStream(b"busy"))
        return httpx.Response(200, stream=TrackedStream(json.dumps(_ok_payload("ok")).encode()))

    m2 = Model(
        model_name="gpt-4o",
        client=httpx.AsyncClient(transport=httpx.MockTransport(tracked_handler)),
        retry_policy=policy,
    )
    res = await m2.agenerate([Message(role="user", content="hi")])
    assert res.message.content == "ok"
    assert closed_flags == [True, True]
