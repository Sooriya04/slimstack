"""Tests for the unified Model engine using httpx.MockTransport."""

import json
from typing import Any

import httpx
import pytest

from slimstack.models import Model, ModelError
from slimstack.types import Message, ToolCall


def _make_mock_client(handler: Any) -> httpx.AsyncClient:
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(transport=transport)


@pytest.mark.asyncio
async def test_successful_generation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        body = json.loads(request.read())
        assert body["model"] == "gpt-4o"
        assert body["messages"] == [{"role": "user", "content": "Hello"}]

        resp_body = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hi there!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
        return httpx.Response(200, json=resp_body)

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", api_key="test-key", client=client)

    response = await model.agenerate([Message(role="user", content="Hello")])
    assert response.message.role == "assistant"
    assert response.message.content == "Hi there!"
    assert response.usage is not None
    assert response.usage.prompt_tokens == 5
    assert response.usage.completion_tokens == 3
    assert response.usage.total_tokens == 8


@pytest.mark.asyncio
async def test_message_serialization_and_tool_call_conversion() -> None:
    recorded_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(json.loads(request.read()))
        resp_body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": json.dumps({"query": "python"}),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": None,
        }
        return httpx.Response(200, json=resp_body)

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    messages = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="Search query"),
        Message(
            role="assistant",
            content=None,
            tool_calls=(ToolCall(id="c1", name="search", arguments={"q": "slimstack"}),),
        ),
        Message(role="tool", content='{"results": 1}', tool_call_id="c1"),
    ]

    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    response = await model.agenerate(messages, tools=tools)

    req = recorded_requests[0]
    assert len(req["messages"]) == 4
    assert req["messages"][0] == {"role": "system", "content": "System prompt"}
    assert req["messages"][1] == {"role": "user", "content": "Search query"}
    assert req["messages"][2]["tool_calls"][0]["id"] == "c1"
    assert req["messages"][2]["tool_calls"][0]["function"]["name"] == "search"
    assert json.loads(req["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {"q": "slimstack"}
    assert req["messages"][3] == {"role": "tool", "content": '{"results": 1}', "tool_call_id": "c1"}
    assert req["tools"] == tools

    assert response.message.role == "assistant"
    assert response.message.content is None
    assert response.message.tool_calls is not None
    assert len(response.message.tool_calls) == 1
    assert response.message.tool_calls[0].id == "call_abc"
    assert response.message.tool_calls[0].name == "lookup"
    assert response.message.tool_calls[0].arguments == {"query": "python"}
    assert response.usage is None


@pytest.mark.asyncio
async def test_missing_and_invalid_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    client = _make_mock_client(handler)
    model = Model(model_name="test-model", client=client)

    response = await model.agenerate([Message(role="user", content="Hi")])
    assert response.usage is None


@pytest.mark.asyncio
async def test_http_error_sanitization() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text='{"error": "Unauthorized sk-super-secret-12345"}')

    client = _make_mock_client(handler)
    model = Model(model_name="test-model", api_key="sk-super-secret-12345", client=client)

    with pytest.raises(ModelError) as exc_info:
        await model.agenerate([Message(role="user", content="Hi")])

    error_str = str(exc_info.value)
    assert exc_info.value.status_code == 401
    assert "sk-super-secret-12345" not in error_str
    assert "[REDACTED]" in error_str


@pytest.mark.asyncio
async def test_auth_configuration_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. API key passed directly
    m1 = Model(model_name="test", api_key="key-direct")
    assert m1.api_key == "key-direct"
    assert m1._get_headers()["Authorization"] == "Bearer key-direct"

    # 2. API key from environment variable
    monkeypatch.setenv("OPENAI_API_KEY", "key-from-env")
    m2 = Model(model_name="test")
    assert m2.api_key == "key-from-env"
    assert m2._get_headers()["Authorization"] == "Bearer key-from-env"

    # 3. No API key (e.g. local Ollama)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    m3 = Model(model_name="test", base_url="http://localhost:11434/v1/")
    assert m3.api_key is None
    assert "Authorization" not in m3._get_headers()
    assert m3.base_url == "http://localhost:11434/v1"


@pytest.mark.asyncio
async def test_streaming_text_chunks_and_done() -> None:
    sse_body = (
        b": ping\n\n"
        b"data: {\"choices\": [{\"delta\": {\"content\": \"Hello\"}}]}\n\n"
        b"data: malformed-json\n\n"
        b"data: {\"choices\": [{\"delta\": {\"content\": \" world\"}}]}\n\n"
        b"data: {\"choices\": [{\"delta\": {}, \"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 2, \"total_tokens\": 5}}\n\n"
        b"data: [DONE]\n\n"
        b"data: {\"choices\": [{\"delta\": {\"content\": \"after done\"}}]}\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body)

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    chunks = [chunk async for chunk in model.astream([Message(role="user", content="Hi")])]

    assert len(chunks) == 3
    assert chunks[0].delta == "Hello"
    assert chunks[0].finish_reason is None
    assert chunks[0].usage is None

    assert chunks[1].delta == " world"
    assert chunks[1].finish_reason is None

    assert chunks[2].delta == ""
    assert chunks[2].finish_reason == "stop"
    assert chunks[2].usage is not None
    assert chunks[2].usage.total_tokens == 5


@pytest.mark.asyncio
async def test_streaming_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    with pytest.raises(ModelError) as exc_info:
        async for _ in model.astream([Message(role="user", content="Hi")]):
            pass

    assert exc_info.value.status_code == 500
    assert "HTTP 500 streaming error" in str(exc_info.value)


@pytest.mark.asyncio
async def test_client_lifecycle_external_vs_internal() -> None:
    # 1. External client must NOT be closed automatically
    user_client = httpx.AsyncClient()
    model_external = Model(model_name="gpt-4o", client=user_client)
    await model_external.aclose()
    assert not user_client.is_closed
    await user_client.aclose()

    # 2. Internal client MUST be closed on aclose()
    model_internal = Model(model_name="gpt-4o")
    internal_client = model_internal._client
    assert not internal_client.is_closed
    await model_internal.aclose()
    assert internal_client.is_closed

    # 3. Async context manager properly closes internal client
    async with Model(model_name="gpt-4o") as ctx_model:
        ctx_client = ctx_model._client
        assert not ctx_client.is_closed
    assert ctx_client.is_closed


@pytest.mark.asyncio
async def test_scalar_tool_arguments_wrapped_in_dict() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        resp_body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_123",
                                "type": "function",
                                "function": {
                                    "name": "calc",
                                    "arguments": "42",  # scalar JSON number
                                },
                            }
                        ],
                    }
                }
            ]
        }
        return httpx.Response(200, json=resp_body)

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    response = await model.agenerate([Message(role="user", content="calc")])
    assert response.message.tool_calls is not None
    assert response.message.tool_calls[0].arguments == {"raw": 42}


@pytest.mark.asyncio
async def test_empty_tool_calls_omitted_and_tool_null_content_coerced() -> None:
    recorded_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(json.loads(request.read()))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "done"}}]},
        )

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    messages = [
        Message(role="assistant", content="thought", tool_calls=()),  # empty tuple
        Message(role="tool", content=None, tool_call_id="call_999"),  # null content
    ]

    await model.agenerate(messages)

    req = recorded_requests[0]
    # Empty tool_calls must NOT be serialized as "tool_calls": []
    assert "tool_calls" not in req["messages"][0]
    # Tool message with content=None must be serialized as ""
    assert req["messages"][1]["content"] == ""
    assert req["messages"][1]["tool_call_id"] == "call_999"


@pytest.mark.asyncio
async def test_network_timeout_and_non_json_response() -> None:
    # 1. Connection timeout wrapping
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("Connection timed out to gateway")

    client_timeout = _make_mock_client(timeout_handler)
    model_timeout = Model(model_name="gpt-4o", client=client_timeout)

    with pytest.raises(ModelError) as exc_info:
        await model_timeout.agenerate([Message(role="user", content="Hi")])
    assert "Network error communicating with" in str(exc_info.value)
    assert "Connection timed out" in str(exc_info.value)

    # 2. 200 OK with non-JSON HTML body
    def html_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html><body>502 Bad Gateway</body></html>")

    client_html = _make_mock_client(html_handler)
    model_html = Model(model_name="gpt-4o", client=client_html)

    with pytest.raises(ModelError) as exc_info:
        await model_html.agenerate([Message(role="user", content="Hi")])
    assert "Failed to parse JSON response from" in str(exc_info.value)


@pytest.mark.asyncio
async def test_short_api_key_does_not_over_redact() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="Invalid keyword provided in query")

    # Key is only 3 chars long ("key")
    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", api_key="key", client=client)

    with pytest.raises(ModelError) as exc_info:
        await model.agenerate([Message(role="user", content="Hi")])

    # Should NOT over-redact "keyword" into "[REDACTED]word"
    assert "Invalid keyword provided in query" in str(exc_info.value)


def test_model_name_and_alias() -> None:
    # 1. Positional model name
    m1 = Model("gpt-4o")
    assert m1.model_name == "gpt-4o"

    # 2. Keyword model_name
    m2 = Model(model_name="gpt-4o-mini")
    assert m2.model_name == "gpt-4o-mini"

    # 3. Keyword model alias
    m3 = Model(model="claude-3-5-sonnet")
    assert m3.model_name == "claude-3-5-sonnet"

    # 4. Neither raises ValueError
    with pytest.raises(ValueError, match="A model name must be provided"):
        Model()


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [[], "oops", None, 42])
async def test_non_dict_provider_response_raises_model_error(payload: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=json.dumps(payload))

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    with pytest.raises(ModelError, match="Expected dict response from provider"):
        await model.agenerate([Message(role="user", content="Hi")])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage_payload",
    [
        {"prompt_tokens": True, "completion_tokens": 0, "total_tokens": 1},
        {"prompt_tokens": 1, "completion_tokens": False, "total_tokens": 1},
        {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": True},
    ],
)
async def test_boolean_usage_counts_ignored(usage_payload: dict[str, Any]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": usage_payload,
            },
        )

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    response = await model.agenerate([Message(role="user", content="Hi")])
    assert response.usage is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"choices": []},
        {"choices": None},
        {"choices": ["bad"]},
        {"choices": [{"message": "bad"}]},
        [],
    ],
)
async def test_agenerate_malformed_provider_payload_raises_model_error(payload: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    with pytest.raises(ModelError):
        await model.agenerate([Message(role="user", content="Hi")])


@pytest.mark.asyncio
async def test_agenerate_invalid_message_validation_wrapped_in_model_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "invalid_role", "content": "hello"}}]},
        )

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    with pytest.raises(ModelError, match="Invalid message format in provider response") as exc_info:
        await model.agenerate([Message(role="user", content="Hi")])
    assert exc_info.value.__cause__ is not None



@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_args", "expected_args"),
    [
        ("{bad", {"raw": "{bad"}),
        ({"city": "NYC"}, {"city": "NYC"}),
        (None, {"raw": None}),
    ],
)
async def test_tool_call_argument_parsing_variants(
    raw_args: Any, expected_args: dict[str, Any]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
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
                                    "function": {"name": "fn", "arguments": raw_args},
                                }
                            ],
                        }
                    }
                ]
            },
        )

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    response = await model.agenerate([Message(role="user", content="Hi")])
    assert response.message.tool_calls is not None
    assert response.message.tool_calls[0].arguments == expected_args

    # Non-dict tool call entries are skipped, yielding tool_calls is None
    def non_dict_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "fallback",
                            "tool_calls": [None],
                        }
                    }
                ]
            },
        )

    model_non_dict = Model(model_name="gpt-4o", client=_make_mock_client(non_dict_handler))
    resp_non_dict = await model_non_dict.agenerate([Message(role="user", content="Hi")])
    assert resp_non_dict.message.tool_calls is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage_payload",
    [
        "bad",
        {},
        {"prompt_tokens": -1, "completion_tokens": 0, "total_tokens": 0},
        {"prompt_tokens": "1", "completion_tokens": 0, "total_tokens": 1},
        {"prompt_tokens": True, "completion_tokens": 0, "total_tokens": 1},
    ],
)
async def test_invalid_usage_payloads_ignored(usage_payload: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": usage_payload,
            },
        )

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    response = await model.agenerate([Message(role="user", content="Hi")])
    assert response.usage is None


@pytest.mark.asyncio
async def test_streaming_empty_choices_usage_null_delta_and_eof_without_done() -> None:
    sse_body = (
        b'data: {"choices": [{"delta": {"content": null}}]}\n\n'
        b'data: {"choices": [{"delta": {"content": "Hi"}}]}\n\n'
        b'data: {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body)

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    chunks = [c async for c in model.astream([Message(role="user", content="Hi")])]
    assert len(chunks) == 3
    assert chunks[0].delta == ""
    assert chunks[1].delta == "Hi"
    assert chunks[2].delta == ""
    assert chunks[2].usage is not None
    assert chunks[2].usage.total_tokens == 5


@pytest.mark.asyncio
async def test_streaming_error_redacts_api_key_and_wraps_midstream_network_error() -> None:
    secret = "sk-stream-secret-98765"

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, content=f"Invalid key {secret}".encode())

    model_err = Model(model_name="gpt-4o", api_key=secret, client=_make_mock_client(err_handler))
    with pytest.raises(ModelError) as exc_info:
        async for _ in model_err.astream([Message(role="user", content="Hi")]):
            pass
    assert exc_info.value.status_code == 401
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    class FailingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            yield b'data: {"choices": [{"delta": {"content": "Part1"}}]}\n\n'
            raise httpx.ReadError("mid-stream disconnect")

    def stream_fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=FailingStream())

    model_fail = Model(model_name="gpt-4o", client=_make_mock_client(stream_fail_handler))
    received: list[str] = []
    with pytest.raises(ModelError, match="Network error during streaming"):
        async for chunk in model_fail.astream([Message(role="user", content="Hi")]):
            received.append(chunk.delta)
    assert received == ["Part1"]


@pytest.mark.asyncio
async def test_auth_and_network_error_sanitization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-should-be-suppressed")
    seen_headers: list[httpx.Headers] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    model_no_auth = Model(model_name="gpt-4o", api_key="", client=_make_mock_client(ok_handler))
    await model_no_auth.agenerate([Message(role="user", content="Hi")])
    assert "authorization" not in seen_headers[0]

    secret = "sk-req-err-secret-54321"

    def req_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.RequestError(f"Failed calling with {secret}", request=request)

    model_req_err = Model(
        model_name="gpt-4o",
        api_key=secret,
        client=_make_mock_client(req_err_handler),
    )
    with pytest.raises(ModelError) as exc_info:
        await model_req_err.agenerate([Message(role="user", content="Hi")])
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


@pytest.mark.asyncio
async def test_model_async_context_manager() -> None:
    async with Model("test-model") as model:
        assert isinstance(model, Model)
        assert not model._client.is_closed
    assert model._client.is_closed


@pytest.mark.asyncio
async def test_astream_midstream_server_error_event() -> None:
    sse_body = (
        b'data: {"choices": [{"delta": {"content": "Starting"}}]}\n\n'
        b'data: {"error": {"message": "Rate limit exceeded"}}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body)

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    chunks = []
    with pytest.raises(ModelError, match="Streaming error from .* Rate limit exceeded"):
        async for chunk in model.astream([Message(role="user", content="Hi")]):
            chunks.append(chunk.delta)

    assert chunks == ["Starting"]


@pytest.mark.asyncio
async def test_astream_forces_stream_true_overriding_kwargs() -> None:
    recorded_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_payloads.append(json.loads(request.read()))
        return httpx.Response(200, content=b'data: [DONE]\n\n')

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)

    async for _ in model.astream([Message(role="user", content="Hi")], stream=False):
        pass

    assert len(recorded_payloads) == 1
    assert recorded_payloads[0]["stream"] is True


@pytest.mark.asyncio
async def test_agenerate_and_astream_protect_model_and_messages_from_kwargs() -> None:
    recorded_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read())
        recorded_payloads.append(body)
        if body.get("stream"):
            return httpx.Response(200, content=b"data: [DONE]\n\n")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    client = _make_mock_client(handler)
    model = Model(model_name="gpt-4o", client=client)
    msgs = [Message(role="user", content="Real prompt")]

    await model.agenerate(
        msgs,
        model="hijacked-model",
        temperature=0.3,
    )
    async for _ in model.astream(
        msgs,
        model="hijacked-model",
        temperature=0.3,
    ):
        pass

    assert len(recorded_payloads) == 2
    for payload in recorded_payloads:
        assert payload["model"] == "gpt-4o"
        assert payload["messages"] == [{"role": "user", "content": "Real prompt"}]
        assert payload["temperature"] == 0.3

    with pytest.raises(TypeError, match="multiple values for argument 'messages'"):
        await model.agenerate(msgs, messages=[{"role": "user", "content": "Hijacked"}])  # type: ignore[misc]


def test_retry_policy_defaults_custom_and_immutability() -> None:
    from pydantic import ValidationError

    from slimstack import RetryPolicy

    default_policy = RetryPolicy()
    assert default_policy.max_attempts == 3
    assert default_policy.initial_delay == 0.5
    assert default_policy.max_delay == 30.0
    assert default_policy.backoff_factor == 2.0
    assert default_policy.jitter == 0.1
    assert default_policy.retry_statuses == frozenset({408, 429, 500, 502, 503, 504})
    assert default_policy.respect_retry_after is True

    custom_policy = RetryPolicy(
        max_attempts=5,
        initial_delay=0.25,
        max_delay=10.0,
        backoff_factor=1.5,
        jitter=0.0,
        retry_statuses=[429, 503],  # type: ignore[arg-type]
        respect_retry_after=False,
    )
    assert custom_policy.max_attempts == 5
    assert custom_policy.initial_delay == 0.25
    assert custom_policy.max_delay == 10.0
    assert custom_policy.backoff_factor == 1.5
    assert custom_policy.jitter == 0.0
    assert custom_policy.retry_statuses == frozenset({429, 503})
    assert custom_policy.respect_retry_after is False

    # Frozen / immutable
    with pytest.raises(ValidationError):
        custom_policy.max_attempts = 10  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"max_attempts": -1},
        {"max_attempts": True},
        {"initial_delay": -0.1},
        {"initial_delay": float("nan")},
        {"initial_delay": True},
        {"max_delay": -1.0},
        {"max_delay": float("inf")},
        {"initial_delay": 5.0, "max_delay": 2.0},
        {"backoff_factor": 0.9},
        {"backoff_factor": -2.0},
        {"jitter": -0.01},
        {"jitter": 1.01},
        {"retry_statuses": [200]},
        {"retry_statuses": [399]},
        {"retry_statuses": [600]},
        {"retry_statuses": [True]},
        {"retry_statuses": "500"},
        {"max_attempts": "not-an-int"},
    ],
)
def test_retry_policy_validation_errors(kwargs: dict[str, Any]) -> None:
    from pydantic import ValidationError

    from slimstack import RetryPolicy

    with pytest.raises(ValidationError):
        RetryPolicy(**kwargs)


def test_model_retry_policy_integration_and_backward_compatibility() -> None:
    from slimstack import Model as PublicModel
    from slimstack import RetryPolicy

    client = _make_mock_client(lambda req: httpx.Response(200, json={}))
    m_default = PublicModel(model_name="gpt-4o", client=client)
    assert m_default.retry_policy is None

    policy = RetryPolicy(max_attempts=4, initial_delay=0.2, max_delay=4.0)
    m_with_policy = PublicModel(model_name="gpt-4o", client=client, retry_policy=policy)
    assert m_with_policy.retry_policy is policy

    with pytest.raises(TypeError, match="RetryPolicy"):
        PublicModel(model_name="gpt-4o", client=client, retry_policy="invalid")  # type: ignore[arg-type]




