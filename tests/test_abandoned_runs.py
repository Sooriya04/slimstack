"""Tests for Phase 9E.4: Abandoned & Expired Run Management."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio

from slimstack import (
    Agent,
    AgentState,
    CheckpointError,
    InMemoryCheckpointStore,
    JSONLCheckpointStore,
    Model,
    RunRecoveryInfo,
    SQLiteCheckpointStore,
    assess_run_recovery,
    tool,
)
from slimstack.types.messages import Message, ToolCall


@pytest_asyncio.fixture(params=["memory", "jsonl", "sqlite"])
async def store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    kind = request.param
    if kind == "memory":
        yield InMemoryCheckpointStore()
    elif kind == "jsonl":
        yield JSONLCheckpointStore(tmp_path / "jsonl")
    else:
        async with SQLiteCheckpointStore(tmp_path / "cp.db") as s:
            yield s


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _text_payload(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _sse_response(text: str) -> httpx.Response:
    chunk = {
        "id": "s1",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}],
    }
    body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8")
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


def _mock_model(responses: list[httpx.Response]) -> Model:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    return Model(
        model_name="gpt-4o-mini",
        api_key="test-key",
        base_url="https://api.example.com/v1",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def test_assess_run_recovery_eligibility_and_validation() -> None:
    now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    stale_ts = _iso(now - timedelta(seconds=600))
    fresh_ts = _iso(now - timedelta(seconds=30))
    tc = ToolCall(id="c1", name="op", arguments={})

    # Healthy long-running run (< stale_after_seconds)
    healthy = assess_run_recovery(
        AgentState(run_id="h", status="running", updated_at=fresh_ts),
        stale_after_seconds=300,
        now=now,
    )
    assert healthy.is_abandoned is False
    assert healthy.resumable is True

    # Stale running & resuming
    stale_run = assess_run_recovery(
        AgentState(run_id="sr", status="running", updated_at=stale_ts),
        stale_after_seconds=300,
        now=now,
    )
    assert stale_run.is_abandoned is True
    assert stale_run.resumable is True
    assert stale_run.requires_recover_abandoned is False

    stale_res = assess_run_recovery(
        AgentState(run_id="srs", status="resuming", updated_at=stale_ts),
        stale_after_seconds=300,
        now=now,
    )
    assert stale_res.is_abandoned is True
    assert stale_res.resumable is True
    assert stale_res.requires_recover_abandoned is True

    # Healthy active resuming (< threshold)
    fresh_res = assess_run_recovery(
        AgentState(run_id="frs", status="resuming", updated_at=fresh_ts),
        stale_after_seconds=300,
        now=now,
    )
    assert fresh_res.is_abandoned is False
    assert fresh_res.resumable is False
    assert fresh_res.requires_recover_abandoned is True

    # Protected awaiting_approval never marked abandoned
    wait = assess_run_recovery(
        AgentState(
            run_id="w",
            status="awaiting_approval",
            pending_tool_calls=(tc,),
            updated_at=stale_ts,
        ),
        stale_after_seconds=300,
        now=now,
    )
    assert wait.is_abandoned is False
    assert wait.resumable is False
    assert wait.requires_hitl_approval is True

    # Failed & completed
    failed = assess_run_recovery(
        AgentState(run_id="f", status="failed", updated_at=stale_ts),
        stale_after_seconds=300,
        now=now,
    )
    assert failed.is_abandoned is False
    assert failed.resumable is True

    done = assess_run_recovery(
        AgentState(run_id="d", status="completed", updated_at=stale_ts),
        stale_after_seconds=300,
        now=now,
    )
    assert done.is_abandoned is False
    assert done.resumable is False

    with pytest.raises(ValueError):
        assess_run_recovery(AgentState(), stale_after_seconds=0)
    with pytest.raises(ValueError):
        assess_run_recovery(AgentState(), stale_after_seconds=True)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_list_abandoned_runs_and_agent_inspect(store: Any) -> None:
    now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    stale_ts = _iso(now - timedelta(seconds=500))
    fresh_ts = _iso(now - timedelta(seconds=10))
    tc = ToolCall(id="c1", name="op", arguments={})

    await store.save_state(
        AgentState(run_id="abandoned-run", sequence=1, status="running", updated_at=stale_ts)
    )
    await store.save_state(
        AgentState(run_id="abandoned-res", sequence=2, status="resuming", updated_at=stale_ts)
    )
    await store.save_state(
        AgentState(run_id="healthy-run", sequence=1, status="running", updated_at=fresh_ts)
    )
    await store.save_state(
        AgentState(
            run_id="wait-hitl",
            sequence=1,
            status="awaiting_approval",
            pending_tool_calls=(tc,),
            updated_at=stale_ts,
        )
    )
    await store.save_state(
        AgentState(run_id="done", sequence=1, status="completed", updated_at=stale_ts)
    )

    abandoned = await store.list_abandoned_runs(stale_after_seconds=300, now=now)
    assert all(isinstance(r, RunRecoveryInfo) for r in abandoned)
    assert [r.run_id for r in abandoned] == ["abandoned-res", "abandoned-run"]

    # Inspection does not mutate or auto-resume/delete anything
    agent = Agent(model=_mock_model([]), checkpoint_store=store)
    info = await agent.inspect_run_recovery("abandoned-res", stale_after_seconds=300, now=now)
    assert info is not None
    assert info.is_abandoned is True
    assert info.requires_recover_abandoned is True
    assert await agent.inspect_run_recovery("missing") is None
    assert (await store.load_state("abandoned-res")).status == "resuming"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_explicit_recover_abandoned_stream_and_concurrent(store: Any) -> None:
    now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    stale_ts = _iso(now - timedelta(seconds=500))

    # 1. Streaming resume with recover_abandoned=True
    await store.save_state(
        AgentState(
            run_id="stream-ab",
            sequence=2,
            status="resuming",
            iteration=1,
            messages=(Message(role="user", content="hi"),),
            turn_messages=(Message(role="user", content="hi"),),
            updated_at=stale_ts,
        )
    )
    agent_s = Agent(model=_mock_model([_sse_response("back!")]), checkpoint_store=store)
    with pytest.raises(CheckpointError, match="already resuming"):
        async for _ in agent_s.astream_resume_run("stream-ab"):
            pass
    chunks = [
        c async for c in agent_s.astream_resume_run("stream-ab", recover_abandoned=True)
    ]
    assert "".join(c.delta for c in chunks) == "back!"
    assert (await store.load_state("stream-ab")).status == "completed"  # type: ignore[union-attr]

    # 2. Concurrent recover_abandoned=True allows only one winner
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    @tool
    async def slow() -> str:
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return "ok"

    tc = ToolCall(id="c1", name="slow", arguments={})
    u = Message(role="user", content="go")
    a = Message(role="assistant", content=None, tool_calls=(tc,))
    await store.save_state(
        AgentState(
            run_id="conc-ab",
            sequence=3,
            status="resuming",
            iteration=1,
            messages=(u, a),
            turn_messages=(u, a),
            pending_tool_calls=(tc,),
            updated_at=stale_ts,
        )
    )
    ag1 = Agent(
        model=_mock_model([httpx.Response(200, json=_text_payload("done1"))]),
        tools=[slow],
        checkpoint_store=store,
    )
    ag2 = Agent(
        model=_mock_model([httpx.Response(200, json=_text_payload("done2"))]),
        tools=[slow],
        checkpoint_store=store,
    )
    t1 = asyncio.create_task(ag1.resume_run("conc-ab", recover_abandoned=True))
    await entered.wait()
    t2 = asyncio.create_task(ag2.resume_run("conc-ab", recover_abandoned=True))
    await asyncio.sleep(0.02)
    release.set()
    r1, r2 = await asyncio.gather(t1, t2, return_exceptions=True)
    assert not isinstance(r1, Exception)
    assert isinstance(r2, CheckpointError)
    assert calls == 1
