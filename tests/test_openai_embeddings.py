"""Tests for OpenAIEmbeddings using httpx.MockTransport."""

import asyncio
import json
from typing import Any

import httpx
import pytest

import slimstack
from slimstack.embeddings import Embedder, EmbeddingError, OpenAIEmbeddings


def _make_mock_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_exports_and_protocol() -> None:
    assert slimstack.OpenAIEmbeddings is OpenAIEmbeddings
    client = _make_mock_client(lambda req: httpx.Response(200, json={"data": []}))
    emb = OpenAIEmbeddings(model="text-embedding-3-small", api_key="k", client=client)
    assert isinstance(emb, Embedder)


def test_init_validation() -> None:
    with pytest.raises(ValueError):
        OpenAIEmbeddings(model="")
    with pytest.raises(ValueError):
        OpenAIEmbeddings(model="   ")
    with pytest.raises(ValueError):
        OpenAIEmbeddings(model="m", dimensions=0)
    with pytest.raises(ValueError):
        OpenAIEmbeddings(model="m", dimensions=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OpenAIEmbeddings(model="m", batch_size=0)
    with pytest.raises(ValueError):
        OpenAIEmbeddings(model="m", batch_size=True)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_embed_query_and_headers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://custom.example/v1/embeddings"
        assert request.headers["authorization"] == "Bearer secret-key"
        body = json.loads(request.read())
        assert body == {
            "model": "text-embedding-3-small",
            "input": ["hello"],
            "dimensions": 2,
        }
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2.5]}]})

    client = _make_mock_client(handler)
    emb = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key="secret-key",
        base_url="https://custom.example/v1/",
        dimensions=2,
        client=client,
    )
    vec = await emb.embed_query("hello")
    assert vec == [1.0, 2.5]
    assert emb.dimensions == 2


@pytest.mark.asyncio
async def test_embed_documents_ordering_and_dimension_discovery() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        body = json.loads(request.read())
        assert "dimensions" not in body
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.3, 0.4]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            },
        )

    client = _make_mock_client(handler)
    emb = OpenAIEmbeddings(model="nomic-embed-text", api_key="", client=client)
    assert emb.dimensions is None

    vecs = await emb.embed_documents(["first", "second"])
    assert vecs == [[0.1, 0.2], [0.3, 0.4]]
    assert emb.dimensions == 2


@pytest.mark.asyncio
async def test_empty_documents_skips_http() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP request should not be made for empty batch")

    emb = OpenAIEmbeddings(model="m", api_key="k", client=_make_mock_client(handler))
    assert await emb.embed_documents([]) == []


@pytest.mark.asyncio
async def test_dimension_mismatch_across_calls() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        vec = [0.1, 0.2] if calls == 1 else [0.1, 0.2, 0.3]
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": vec}]})

    emb = OpenAIEmbeddings(model="m", api_key="k", client=_make_mock_client(handler))
    assert await emb.embed_query("one") == [0.1, 0.2]
    with pytest.raises(EmbeddingError, match="dimensions"):
        await emb.embed_query("two")


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 401, 403, 429, 500, 503])
async def test_http_errors_and_sanitization(status_code: int) -> None:
    secret = "sk-super-secret-12345"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text=f"bad key {secret}")

    emb = OpenAIEmbeddings(model="m", api_key=secret, client=_make_mock_client(handler))
    with pytest.raises(EmbeddingError) as exc_info:
        await emb.embed_query("hi")
    assert exc_info.value.status_code == status_code
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


@pytest.mark.asyncio
async def test_network_and_timeout_errors() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    emb_timeout = OpenAIEmbeddings(model="m", api_key="k", client=_make_mock_client(timeout_handler))
    with pytest.raises(EmbeddingError, match="timed out"):
        await emb_timeout.embed_query("hi")

    def net_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    emb_net = OpenAIEmbeddings(model="m", api_key="k", client=_make_mock_client(net_handler))
    with pytest.raises(EmbeddingError, match="HTTP error"):
        await emb_net.embed_query("hi")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}, {"index": 0, "embedding": [0.2]}]}),
        httpx.Response(200, json={"data": [{"index": 1, "embedding": [0.1]}]}),
        httpx.Response(200, json={"data": []}),
        httpx.Response(200, content=b'{"data": [{"index": 0, "embedding": [NaN]}]}'),
    ],
)
async def test_malformed_responses(response: httpx.Response) -> None:
    emb = OpenAIEmbeddings(model="m", api_key="k", client=_make_mock_client(lambda req: response))
    with pytest.raises(EmbeddingError):
        await emb.embed_query("hi")


@pytest.mark.asyncio
async def test_client_lifecycle() -> None:
    external_client = _make_mock_client(lambda req: httpx.Response(200, json={"data": []}))
    async with OpenAIEmbeddings(model="m", api_key="k", client=external_client) as emb_ext:
        assert emb_ext._client is external_client
    assert not external_client.is_closed
    await external_client.aclose()

    async with OpenAIEmbeddings(model="m", api_key="k") as emb_int:
        internal_client = emb_int._client
        assert not internal_client.is_closed
    assert internal_client.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("texts", "batch_size", "expected_batches"),
    [
        (["a"], 2, [["a"]]),
        (["a", "b"], 2, [["a", "b"]]),
        (["a", "b", "c"], 2, [["a", "b"], ["c"]]),
        (["a", "b", "c", "d", "e"], 2, [["a", "b"], ["c", "d"], ["e"]]),
    ],
)
async def test_batch_processing_splits_and_preserves_order(
    texts: list[str], batch_size: int, expected_batches: list[list[str]]
) -> None:
    seen_batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.read())["input"]
        seen_batches.append(inputs)
        data = [{"index": i, "embedding": [float(len(seen_batches)), float(i)]} for i in range(len(inputs))]
        return httpx.Response(200, json={"data": list(reversed(data))})

    emb = OpenAIEmbeddings(model="m", api_key="k", batch_size=batch_size, client=_make_mock_client(handler))
    vectors = await emb.embed_documents(texts)

    assert seen_batches == expected_batches
    assert len(vectors) == len(texts)
    expected_vectors = [
        [float(b_idx + 1), float(i)]
        for b_idx, batch in enumerate(expected_batches)
        for i in range(len(batch))
    ]
    assert vectors == expected_vectors


@pytest.mark.asyncio
async def test_batch_failure_in_later_batch_raises_without_partial_results() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}, {"index": 1, "embedding": [0.3, 0.4]}]})
        return httpx.Response(429, text="rate limit")

    emb = OpenAIEmbeddings(model="m", api_key="k", batch_size=2, client=_make_mock_client(handler))
    with pytest.raises(EmbeddingError) as exc_info:
        await emb.embed_documents(["a", "b", "c"])
    assert exc_info.value.status_code == 429
    assert calls == 2


@pytest.mark.asyncio
async def test_batch_dimension_mismatch_across_batches() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        vec = [0.1, 0.2] if calls == 1 else [0.1, 0.2, 0.3]
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": vec}]})

    emb = OpenAIEmbeddings(model="m", api_key="k", batch_size=1, client=_make_mock_client(handler))
    with pytest.raises(EmbeddingError, match="dimensions"):
        await emb.embed_documents(["a", "b"])


@pytest.mark.asyncio
async def test_concurrent_dimension_consistency() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        vec = [0.1, 0.2] if calls == 1 else [0.1, 0.2, 0.3]
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": vec}]})

    emb = OpenAIEmbeddings(model="m", api_key="k", client=_make_mock_client(handler))
    results = await asyncio.gather(
        emb.embed_query("one"),
        emb.embed_query("two"),
        return_exceptions=True,
    )
    assert any(isinstance(r, list) and r == [0.1, 0.2] for r in results)
    assert any(isinstance(r, EmbeddingError) for r in results)
