"""Offline verification test for examples/rag_chatbot.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from slimstack import Model, OpenAIEmbeddings, SQLiteCheckpointStore

_SPEC = importlib.util.spec_from_file_location(
    "rag_chatbot",
    Path(__file__).resolve().parents[1] / "examples" / "rag_chatbot.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
build_rag_agent = _MOD.build_rag_agent


@pytest.mark.asyncio
async def test_rag_chatbot_pipeline_offline(tmp_path: Path) -> None:
    doc = tmp_path / "guide.md"
    doc.write_text(
        "# SlimStack Guide\n\nSlimStack uses SQLiteCheckpointStore for durable runs.\n",
        encoding="utf-8",
    )

    def embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read())
        inputs = body["input"]
        if isinstance(inputs, str):
            inputs = [inputs]
        data = [
            {"object": "embedding", "index": i, "embedding": [1.0, 0.0, 0.0]}
            for i in range(len(inputs))
        ]
        return httpx.Response(200, json={"object": "list", "data": data})

    chat_turn = 0

    def chat_handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_turn
        chat_turn += 1
        if chat_turn == 1:
            return httpx.Response(
                200,
                json={
                    "id": "c1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_knowledge_base",
                                            "arguments": json.dumps({"query": "checkpoint store"}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "c2",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "SlimStack uses SQLiteCheckpointStore (guide.md).",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    embedder = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key="test-key",
        client=httpx.AsyncClient(transport=httpx.MockTransport(embed_handler)),
    )
    model = Model(
        model_name="gpt-4o-mini",
        api_key="test-key",
        client=httpx.AsyncClient(transport=httpx.MockTransport(chat_handler)),
    )

    async with SQLiteCheckpointStore(tmp_path / "rag.db") as store:
        agent = await build_rag_agent(
            [doc],
            model=model,
            embedder=embedder,
            checkpoint_store=store,
        )
        res = await agent.run("What store does SlimStack use?")
        assert "SQLiteCheckpointStore" in (res.content or "")
        assert res.tool_executions == 1
        assert len(await store.list_states(status="completed")) == 1
