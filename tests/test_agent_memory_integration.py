"""Tests for Phase 4D memory-aware context selection, deduplication, and persistence."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from slimstack import (
    Agent,
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryBufferMemory,
    ConversationSummaryMemory,
    ConversationTokenBufferMemory,
    Model,
    ModelError,
    run_agent,
    tool,
)
from slimstack.types import Message


def _mock_model(
    responses: list[dict[str, Any] | Exception],
    recorded_requests: list[dict[str, Any]] | None = None,
) -> Model:
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read())
        if recorded_requests is not None:
            recorded_requests.append(body)
        nxt = next(it)
        if isinstance(nxt, Exception):
            raise nxt
        if body.get("stream"):
            sse = f"data: {json.dumps(nxt)}\n\ndata: [DONE]\n\n".encode()
            return httpx.Response(200, content=sse)
        return httpx.Response(200, json=nxt)

    return Model(
        model_name="test-model",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _ok_resp(text: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def _summary_model(summaries: list[str]) -> Model:
    return _mock_model([_ok_resp(s) for s in summaries])


# ---------------------------------------------------------------------------
# A & B. Memory Compatibility, Retrieval & Injection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_all_five_memory_implementations_with_agent() -> None:
    # 1. ConversationBufferMemory
    buf = ConversationBufferMemory()
    req_buf: list[dict[str, Any]] = []
    agent_buf = Agent(
        model=_mock_model([_ok_resp("Hi Alice"), _ok_resp("You are Alice")], req_buf),
        system_prompt="Sys",
        memory=buf,
    )
    await agent_buf.run("My name is Alice")
    r2 = await agent_buf.run("Who am I?")
    assert r2.content == "You are Alice"
    assert [m["role"] for m in req_buf[1]["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert len(await buf.get_messages()) == 4

    # 2. ConversationBufferWindowMemory
    win = ConversationBufferWindowMemory(k=2)
    req_win: list[dict[str, Any]] = []
    agent_win = Agent(
        model=_mock_model([_ok_resp("A1"), _ok_resp("A2"), _ok_resp("A3")], req_win),
        memory=win,
    )
    await agent_win.run("Q1")
    await agent_win.run("Q2")
    await agent_win.run("Q3")
    assert [m["content"] for m in req_win[2]["messages"]] == ["Q2", "A2", "Q3"]

    # 3. ConversationSummaryMemory (2 add calls per run: user + assistant)
    sum_mem = ConversationSummaryMemory(
        model=_summary_model(["s1", "User Q1, Asst A1", "s3", "User Q1-2, Asst A1-2"])
    )
    req_sum: list[dict[str, Any]] = []
    agent_sum = Agent(
        model=_mock_model([_ok_resp("A1"), _ok_resp("A2")], req_sum),
        system_prompt="Sys",
        memory=sum_mem,
    )
    await agent_sum.run("Q1")
    await agent_sum.run("Q2")
    assert req_sum[1]["messages"][0] == {"role": "system", "content": "Sys"}
    assert req_sum[1]["messages"][1]["role"] == "system"
    assert "User Q1, Asst A1" in req_sum[1]["messages"][1]["content"]
    assert req_sum[1]["messages"][2] == {"role": "user", "content": "Q2"}

    # 4. ConversationSummaryBufferMemory
    sbuf = ConversationSummaryBufferMemory(model=_summary_model(["s1"]), max_token_limit=200)
    await sbuf.add(Message(role="user", content="Prior"))
    req_sbuf: list[dict[str, Any]] = []
    agent_sbuf = Agent(model=_mock_model([_ok_resp("Done")], req_sbuf), memory=sbuf)
    await agent_sbuf.run("Now")
    assert [m["content"] for m in req_sbuf[0]["messages"]] == ["Prior", "Now"]

    # 5. ConversationTokenBufferMemory
    tbuf = ConversationTokenBufferMemory(max_token_limit=200)
    await tbuf.add(Message(role="user", content="Tokened"))
    req_tbuf: list[dict[str, Any]] = []
    agent_tbuf = Agent(model=_mock_model([_ok_resp("Ok")], req_tbuf), memory=tbuf)
    await agent_tbuf.run("Next")
    assert [m["content"] for m in req_tbuf[0]["messages"]] == ["Tokened", "Next"]


# ---------------------------------------------------------------------------
# C. Duplicate Prevention
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_duplicate_prevention_preserves_repeated_user_turns_and_dedups_overlap() -> None:
    mem = ConversationBufferMemory()
    await mem.add(Message(role="system", content="Sys"))
    await mem.add(Message(role="user", content="ping"))
    await mem.add(Message(role="assistant", content="pong"))

    # 1. Legitimate repeated user message ("ping") is NOT dropped
    req1: list[dict[str, Any]] = []
    agent1 = Agent(
        model=_mock_model([_ok_resp("pong 2")], req1),
        system_prompt="Sys",
        memory=mem,
    )
    await agent1.run("ping")
    # System prompt appears only once; both "ping" turns are preserved
    assert [m["content"] for m in req1[0]["messages"]] == [
        "Sys",
        "ping",
        "pong",
        "ping",
    ]

    # 2. Caller passing overlapping prefix [ping, pong 2, new_q] does not duplicate [ping, pong 2]
    req2: list[dict[str, Any]] = []
    agent2 = Agent(
        model=_mock_model([_ok_resp("ans")], req2),
        system_prompt="Sys",
        memory=mem,
    )
    await agent2.run(
        [
            Message(role="user", content="ping"),
            Message(role="assistant", content="pong 2"),
            Message(role="user", content="new_q"),
        ]
    )
    assert [m["content"] for m in req2[0]["messages"]] == [
        "Sys",
        "ping",
        "pong",
        "ping",
        "pong 2",
        "new_q",
    ]


# ---------------------------------------------------------------------------
# D. Memory-Aware Token Budget & Phase 4C Reduction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_respects_token_budget_and_drops_oversized_summary_before_pinned() -> None:
    # Old memory messages evicted by Phase 4C before current turn
    mem = ConversationBufferMemory()
    await mem.add(Message(role="user", content="Old Q1"))
    await mem.add(Message(role="assistant", content="Old A1"))
    await mem.add(Message(role="user", content="Old Q2"))
    await mem.add(Message(role="assistant", content="Old A2"))

    req: list[dict[str, Any]] = []
    agent = Agent(
        model=_mock_model([_ok_resp("Ans")], req),
        system_prompt="Sys",
        memory=mem,
        max_context_tokens=20,
        token_counter=lambda _: 10,
    )
    await agent.run("Current")
    assert [m["content"] for m in req[0]["messages"]] == ["Sys", "Current"]

    # Oversized memory summary is dropped so pinned Sys + Current still fit
    sum_mem = ConversationSummaryMemory(
        model=_summary_model(["updated 1", "updated 2"]),
        summary="Very long historical summary",
    )
    req_sum: list[dict[str, Any]] = []
    agent_sum = Agent(
        model=_mock_model([_ok_resp("Ok")], req_sum),
        system_prompt="Sys",
        memory=sum_mem,
        max_context_tokens=20,
        token_counter=lambda _: 10,
    )
    await agent_sum.run("Current")
    assert [m["content"] for m in req_sum[0]["messages"]] == ["Sys", "Current"]


# ---------------------------------------------------------------------------
# E. Persistence, Tool Calls, Streaming, Failures & Cancellation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_persistence_with_tools_failures_and_streaming_cancellation() -> None:
    @tool
    def echo(x: str) -> str:
        """Echo x."""
        return f"echo:{x}"

    mem = ConversationBufferMemory()
    req_run: list[dict[str, Any]] = []
    agent = Agent(
        model=_mock_model(
            [
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "echo", "arguments": '{"x":"hi"}'},
                                    }
                                ],
                            }
                        }
                    ]
                },
                _ok_resp("Final reply"),
            ],
            req_run,
        ),
        tools=[echo],
        memory=mem,
    )
    res = await agent.run("Run echo")
    assert res.content == "Final reply"
    stored = await mem.get_messages()
    assert [m.role for m in stored] == ["user", "assistant", "tool", "assistant"]
    assert stored[1].tool_calls is not None
    assert stored[2].tool_call_id == "c1"

    # Model failure must NOT persist incomplete turn
    failing_agent = Agent(
        model=_mock_model([httpx.ConnectError("down")]),
        memory=mem,
    )
    with pytest.raises(ModelError):
        await failing_agent.run("Will fail")
    assert len(await mem.get_messages()) == 4

    # Streaming completion persists; streaming cancellation does NOT persist
    stream_ok = Agent(
        model=_mock_model(
            [
                {"choices": [{"delta": {"content": "Streamed"}, "finish_reason": "stop"}]},
            ]
        ),
        memory=mem,
    )
    chunks = [c.delta async for c in stream_ok.astream("Stream Q")]
    assert "".join(chunks) == "Streamed"
    assert len(await mem.get_messages()) == 6

    stream_cancel = Agent(
        model=_mock_model(
            [
                {"choices": [{"delta": {"content": "Partial"}, "finish_reason": None}]},
            ]
        ),
        memory=mem,
    )
    gen = stream_cancel.astream("Cancelled Q")
    first = await anext(gen)
    assert first.delta == "Partial"
    await gen.aclose()
    assert len(await mem.get_messages()) == 6


# ---------------------------------------------------------------------------
# F. Backward Compatibility & Validation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_memory_validation_and_run_agent_compat() -> None:
    model = _mock_model([_ok_resp("Done")])
    with pytest.raises(TypeError, match="memory must implement"):
        Agent(model=model, memory="invalid")

    mem = ConversationBufferMemory()
    res = await run_agent(model=model, input_or_messages="Hi", memory=mem)
    assert res.content == "Done"
    assert [m.content for m in await mem.get_messages()] == ["Hi", "Done"]
