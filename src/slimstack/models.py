"""Unified model engine for OpenAI-compatible chat completion endpoints."""

from __future__ import annotations

import asyncio
import json
import math
import os
from typing import Any, AsyncIterator

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from slimstack._http import _AsyncHTTPClientMixin, _validate_timeout
from slimstack._retry import _compute_retry_delay
from slimstack.types.engine import ModelResponse, StreamChunk, ToolCallDelta, Usage
from slimstack.types.messages import Message, ToolCall


def _is_retryable_request_error(exc: httpx.RequestError) -> bool:
    """Return True for transient transport, timeout, and protocol errors."""
    return isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            httpx.ProxyError,
        ),
    )


class ModelError(Exception):
    """Exception raised when an error occurs during model communication."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ModelTimeoutError(ModelError, TimeoutError):
    """Exception raised when a model request exceeds its configured timeout."""


class RetryPolicy(BaseModel):
    """Immutable retry configuration for transient Model request failures."""

    model_config = ConfigDict(frozen=True)

    max_attempts: int = Field(default=3, ge=1)
    initial_delay: float = Field(default=0.5, ge=0.0)
    max_delay: float = Field(default=30.0, ge=0.0)
    backoff_factor: float = Field(default=2.0, ge=1.0)
    jitter: float = Field(default=0.1, ge=0.0, le=1.0)
    retry_statuses: frozenset[int] = Field(
        default=frozenset({408, 429, 500, 502, 503, 504})
    )
    respect_retry_after: bool = True

    @field_validator("max_attempts", mode="before")
    @classmethod
    def _reject_bool_int(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("max_attempts must be an integer, not bool.")
        return value

    @field_validator("initial_delay", "max_delay", "backoff_factor", "jitter", mode="before")
    @classmethod
    def _reject_bool_or_non_finite(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Numeric retry field must not be a bool.")
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError("Numeric retry field must be finite.")
        return value

    @field_validator("retry_statuses", mode="before")
    @classmethod
    def _validate_retry_statuses_items(cls, value: Any) -> Any:
        if isinstance(value, (str, bytes, bytearray)):
            raise ValueError("retry_statuses must be a collection of HTTP status codes.")
        if isinstance(value, (set, frozenset, list, tuple)):
            for item in value:
                if isinstance(item, bool):
                    raise ValueError("retry_statuses items must be integers, not bool.")
        return value

    @field_validator("retry_statuses", mode="after")
    @classmethod
    def _validate_retry_statuses_range(cls, value: frozenset[int]) -> frozenset[int]:
        for code in value:
            if code < 400 or code > 599:
                raise ValueError(
                    f"retry_statuses must contain HTTP error codes in 400-599, got {code}."
                )
        return value

    @model_validator(mode="after")
    def _validate_delay_bounds(self) -> RetryPolicy:
        if self.max_delay < self.initial_delay:
            raise ValueError("max_delay must be greater than or equal to initial_delay.")
        return self


class Model(_AsyncHTTPClientMixin):
    """Unified client for OpenAI-compatible /v1/chat/completions endpoints.

    For high-throughput or long-running applications, pass a shared `httpx.AsyncClient`
    via `client=...` or use `async with Model(...) as model:` to properly manage
    connection pooling and socket closure.
    """

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        timeout: float | httpx.Timeout | None = 60.0,
        retry_policy: RetryPolicy | None = None,
        request_timeout: float | None = None,
        *,
        model: str | None = None,
    ) -> None:
        resolved_name = model_name or model
        if not resolved_name:
            raise ValueError("A model name must be provided via 'model_name' or 'model'.")
        if retry_policy is not None and not isinstance(retry_policy, RetryPolicy):
            raise TypeError("retry_policy must be a RetryPolicy instance or None.")
        self.model_name = resolved_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout
        self.retry_policy = retry_policy
        self.request_timeout = _validate_timeout(request_timeout, "request_timeout")
        self._is_external_client = client is not None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    def _serialize_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        serialized: list[dict[str, Any]] = []
        for msg in messages:
            item: dict[str, Any] = {
                "role": msg.role,
                "content": msg.content,
            }
            if msg.role == "tool" and msg.content is None:
                item["content"] = ""
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.tool_call_id is not None:
                item["tool_call_id"] = msg.tool_call_id
            serialized.append(item)
        return serialized

    def _parse_usage(self, raw_usage: Any) -> Usage | None:
        if not isinstance(raw_usage, dict):
            return None
        p_tokens = raw_usage.get("prompt_tokens")
        c_tokens = raw_usage.get("completion_tokens")
        t_tokens = raw_usage.get("total_tokens")
        if all(
            not isinstance(v, bool) and isinstance(v, int) and v >= 0
            for v in (p_tokens, c_tokens, t_tokens)
        ):
            return Usage(
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                total_tokens=t_tokens,
            )
        return None

    def _parse_response(self, data: Any) -> ModelResponse:
        if not isinstance(data, dict):
            raise ModelError(f"Expected dict response from provider, got {type(data).__name__}")
        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            raise ModelError("Provider response contains no choices.")

        choice = choices[0]
        if not isinstance(choice, dict):
            raise ModelError("Invalid choice structure in provider response.")

        choice_msg = choice.get("message", {})
        if not isinstance(choice_msg, dict):
            raise ModelError("Invalid message structure in provider response.")

        role = choice_msg.get("role", "assistant")
        content = choice_msg.get("content")

        try:
            tool_calls: tuple[ToolCall, ...] | None = None
            raw_tool_calls = choice_msg.get("tool_calls")
            if raw_tool_calls and isinstance(raw_tool_calls, list):
                parsed_calls: list[ToolCall] = []
                for tc in raw_tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    tc_id = tc.get("id") or ""
                    fn = tc.get("function", {})
                    name = fn.get("name") or "" if isinstance(fn, dict) else ""
                    raw_args = fn.get("arguments", "{}") if isinstance(fn, dict) else "{}"
                    if isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args)
                            arguments = parsed if isinstance(parsed, dict) else {"raw": parsed}
                        except Exception:
                            arguments = {"raw": raw_args}
                    elif isinstance(raw_args, dict):
                        arguments = raw_args
                    else:
                        arguments = {"raw": raw_args}
                    parsed_calls.append(ToolCall(id=tc_id, name=name, arguments=arguments))
                tool_calls = tuple(parsed_calls) if parsed_calls else None

            message = Message(role=role, content=content, tool_calls=tool_calls)
            usage = self._parse_usage(data.get("usage"))
            return ModelResponse(message=message, usage=usage)
        except ValidationError as exc:
            raise ModelError(f"Invalid message format in provider response: {exc}") from exc

    async def agenerate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        """Generate a complete chat completion response."""
        url = f"{self.base_url}/chat/completions"
        headers = self._get_headers()
        payload: dict[str, Any] = {
            **kwargs,
            "model": self.model_name,
            "messages": self._serialize_messages(messages),
        }
        if tools:
            payload["tools"] = tools

        if self.request_timeout is None:
            return await self._agenerate_with_retry(url, headers, payload)
        try:
            return await asyncio.wait_for(
                self._agenerate_with_retry(url, headers, payload),
                timeout=self.request_timeout,
            )
        except asyncio.TimeoutError:
            raise ModelTimeoutError(
                f"Model request to {self.base_url} timed out after {self.request_timeout}s."
            ) from None

    async def _agenerate_with_retry(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> ModelResponse:
        policy = self.retry_policy
        max_attempts = policy.max_attempts if policy is not None else 1

        for attempt in range(max_attempts):
            is_last_attempt = attempt == max_attempts - 1
            try:
                response = await self._client.post(url, headers=headers, json=payload)
            except httpx.RequestError as exc:
                msg = self._sanitize(str(exc))
                err = ModelError(f"Network error communicating with {self.base_url}: {msg}")
                if policy is None or is_last_attempt or not _is_retryable_request_error(exc):
                    raise err from None
                delay = _compute_retry_delay(policy, attempt)
                await asyncio.sleep(delay)
                continue

            if response.is_error:
                status_code = response.status_code
                retry_after = response.headers.get("Retry-After")
                detail = self._sanitize(response.text)
                await response.aclose()
                err = ModelError(
                    f"HTTP {status_code} error from {self.base_url}: {detail}",
                    status_code=status_code,
                )
                if policy is None or is_last_attempt or status_code not in policy.retry_statuses:
                    raise err
                delay = _compute_retry_delay(policy, attempt, retry_after=retry_after)
                await asyncio.sleep(delay)
                continue

            try:
                data = response.json()
            except Exception as exc:
                raise ModelError(
                    f"Failed to parse JSON response from {self.base_url}: {exc}"
                ) from None
            finally:
                await response.aclose()

            return self._parse_response(data)

        raise AssertionError("Unreachable")

    async def astream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream chat completion tokens incrementally as server-sent events."""
        url = f"{self.base_url}/chat/completions"
        headers = self._get_headers()
        payload: dict[str, Any] = {
            **kwargs,
            "model": self.model_name,
            "messages": self._serialize_messages(messages),
            "stream": True,
        }
        if tools:
            payload["tools"] = tools

        inner = self._astream_with_retry(url, headers, payload)
        if self.request_timeout is None:
            try:
                async for chunk in inner:
                    yield chunk
            finally:
                await inner.aclose()
            return

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.request_timeout
        try:
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise ModelTimeoutError(
                        f"Model stream from {self.base_url} timed out after {self.request_timeout}s."
                    )
                try:
                    chunk = await asyncio.wait_for(inner.__anext__(), timeout=remaining)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    raise ModelTimeoutError(
                        f"Model stream from {self.base_url} timed out after {self.request_timeout}s."
                    ) from None
                yield chunk
        finally:
            await inner.aclose()

    async def _astream_with_retry(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> AsyncIterator[StreamChunk]:
        policy = self.retry_policy
        max_attempts = policy.max_attempts if policy is not None else 1
        emitted_any = False

        for attempt in range(max_attempts):
            is_last_attempt = attempt == max_attempts - 1
            retry_delay: float | None = None

            try:
                async with self._client.stream("POST", url, headers=headers, json=payload) as response:
                    if response.is_error:
                        status_code = response.status_code
                        retry_after = response.headers.get("Retry-After")
                        error_body = await response.aread()
                        detail = self._sanitize(error_body.decode(errors="replace"))
                        err = ModelError(
                            f"HTTP {status_code} streaming error from {self.base_url}: {detail}",
                            status_code=status_code,
                        )
                        if (
                            policy is None
                            or is_last_attempt
                            or status_code not in policy.retry_statuses
                        ):
                            raise err
                        retry_delay = _compute_retry_delay(
                            policy, attempt, retry_after=retry_after
                        )
                    else:
                        async for line in response.aiter_lines():
                            line = line.strip()
                            if not line or line.startswith(":"):
                                continue
                            if line.startswith("data:"):
                                data_str = line[5:].strip()
                            else:
                                continue

                            if data_str == "[DONE]":
                                break

                            try:
                                chunk_data = json.loads(data_str)
                            except Exception:
                                continue

                            if not isinstance(chunk_data, dict):
                                continue

                            if "error" in chunk_data:
                                err_val = chunk_data["error"]
                                err_msg = (
                                    err_val.get("message", str(err_val))
                                    if isinstance(err_val, dict)
                                    else str(err_val)
                                )
                                sanitized_msg = self._sanitize(err_msg)
                                raise ModelError(
                                    f"Streaming error from {self.base_url}: {sanitized_msg}"
                                )

                            choices = chunk_data.get("choices", [])
                            delta_content = ""
                            delta_tool_calls: tuple[ToolCallDelta, ...] | None = None
                            finish_reason = None
                            if choices and isinstance(choices, list):
                                first_choice = choices[0]
                                if isinstance(first_choice, dict):
                                    delta = first_choice.get("delta", {})
                                    if isinstance(delta, dict):
                                        delta_content = delta.get("content") or ""
                                        raw_tcs = delta.get("tool_calls")
                                        if raw_tcs and isinstance(raw_tcs, list):
                                            parsed_tcs: list[ToolCallDelta] = []
                                            for item in raw_tcs:
                                                if not isinstance(item, dict):
                                                    continue
                                                idx = item.get("index", 0)
                                                if (
                                                    isinstance(idx, bool)
                                                    or not isinstance(idx, int)
                                                    or idx < 0
                                                ):
                                                    continue
                                                fn = item.get("function")
                                                fn_dict = fn if isinstance(fn, dict) else {}
                                                parsed_tcs.append(
                                                    ToolCallDelta(
                                                        index=idx,
                                                        id=item.get("id")
                                                        if isinstance(item.get("id"), str)
                                                        else None,
                                                        name=fn_dict.get("name")
                                                        if isinstance(fn_dict.get("name"), str)
                                                        else None,
                                                        arguments_delta=fn_dict.get("arguments")
                                                        if isinstance(
                                                            fn_dict.get("arguments"), str
                                                        )
                                                        else None,
                                                    )
                                                )
                                            if parsed_tcs:
                                                delta_tool_calls = tuple(parsed_tcs)
                                    finish_reason = first_choice.get("finish_reason")

                            chunk_usage = self._parse_usage(chunk_data.get("usage"))

                            emitted_any = True
                            yield StreamChunk(
                                delta=delta_content,
                                tool_calls=delta_tool_calls,
                                finish_reason=finish_reason,
                                usage=chunk_usage,
                            )
                        return
            except httpx.RequestError as exc:
                msg = self._sanitize(str(exc))
                err = ModelError(f"Network error during streaming from {self.base_url}: {msg}")
                if (
                    emitted_any
                    or policy is None
                    or is_last_attempt
                    or not _is_retryable_request_error(exc)
                ):
                    raise err from None
                retry_delay = _compute_retry_delay(policy, attempt)

            if retry_delay is not None:
                await asyncio.sleep(retry_delay)
