"""End-to-end integration tests for Retrieval with OpenAIEmbeddings and all VectorStore backends."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from slimstack import (
    Chunk,
    Document,
    InMemoryVectorStore,
    OpenAIEmbeddings,
    Retrieval,
    RetrievedChunk,
    VectorStore,
)

BACKENDS = ["memory", "chroma", "faiss", "qdrant"]


def _skip_if_missing(backend: str) -> None:
    pkg_map = {"chroma": "chromadb", "faiss": "faiss", "qdrant": "qdrant_client"}
    pkg = pkg_map.get(backend)
    if pkg and importlib.util.find_spec(pkg) is None:
        pytest.skip(f"Optional dependency {pkg!r} is not installed.")


def _make_mock_embedder() -> OpenAIEmbeddings:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        if isinstance(inputs, str):
            inputs = [inputs]
        data = []
        for idx, text in enumerate(inputs):
            vec = [1.0, 0.0, 0.0] if "alpha" in text else [0.0, 1.0, 0.0]
            data.append({"object": "embedding", "index": idx, "embedding": vec})
        return httpx.Response(200, json={"object": "list", "data": data, "model": "text-embedding-3-small"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAIEmbeddings(api_key="test-key", model="text-embedding-3-small", client=client)


@asynccontextmanager
async def _open_store(backend: str, tmp_path: Path, name: str) -> AsyncIterator[VectorStore]:
    _skip_if_missing(backend)
    if backend == "memory":
        yield InMemoryVectorStore(dimensions=3, metric="cosine")
    elif backend == "chroma":
        from slimstack.vectorstores import ChromaVectorStore

        yield ChromaVectorStore(collection_name=name, path=tmp_path / f"ch_{name}", dimensions=3)
    elif backend == "faiss":
        from slimstack.vectorstores import FAISSVectorStore

        yield FAISSVectorStore(dimensions=3, metric="cosine")
    elif backend == "qdrant":
        from slimstack.vectorstores import QdrantVectorStore

        async with QdrantVectorStore(collection_name=name, location=":memory:", dimensions=3) as store:
            yield store
    else:
        raise ValueError(f"Unknown backend: {backend}")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_retrieval_end_to_end_with_openai_embeddings(backend: str, tmp_path: Path) -> None:
    embedder = _make_mock_embedder()
    try:
        async with _open_store(backend, tmp_path, name=f"ret_{backend}") as store:
            retrieval = Retrieval(embedder, store)

            doc = Document(id="doc-1", content="alpha document", metadata={"kind": "doc", "tier": 1})
            chunk_gen = Chunk(id="chk-1", doc_id="doc-1", content="beta chunk", metadata={"kind": "chunk", "tier": 1})
            chunk_pre = Chunk(
                id="chk-2",
                doc_id="doc-1",
                content="gamma precomputed",
                metadata={"kind": "chunk", "tier": 2},
                embedding=[0.0, 0.0, 1.0],
            )

            ids = await retrieval.ingest([doc, chunk_gen, chunk_pre])
            assert ids == ["doc-1", "chk-1", "chk-2"]

            hits = await retrieval.search("alpha query", k=2)
            assert len(hits) == 2
            assert isinstance(hits[0], RetrievedChunk)
            assert hits[0].id == "doc-1"
            assert hits[0].content == "alpha document"
            assert hits[0].metadata == {"kind": "doc", "tier": 1}

            filtered = await retrieval.search("alpha query", k=5, filter={"kind": "chunk", "tier": 2})
            assert [h.id for h in filtered] == ["chk-2"]

            # Delete via VectorStore and re-ingest
            assert await store.delete(["doc-1"]) == 1
            after_del = await retrieval.search("alpha query", k=5)
            assert all(h.id != "doc-1" for h in after_del)

            await retrieval.ingest([doc])
            after_reingest = await retrieval.search("alpha query", k=1)
            assert after_reingest[0].id == "doc-1"
    finally:
        await embedder.aclose()
