"""Tests for Phase 10C: Multi-Agent Coordination (run_parallel_agents & run_sequential_agents)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from slimstack import (
    Agent,
    DelegationError,
    DelegationResult,
    Model,
    run_parallel_agents,
    run_sequential_agents,
)


def _json_response(payload: dict[str, Any], status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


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


def _mock_model(
    responses: list[httpx.Response],
    *,
    seen_requests: list[dict[str, Any]] | None = None,
) -> Model:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if seen_requests is not None:
            seen_requests.append(json.loads(request.read()))
        resp = responses[idx]
        idx += 1
        return resp

    return Model(
        model_name="gpt-4o-mini",
        api_key="test-key",
        base_url="https://api.example.com/v1",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


@pytest.mark.asyncio
async def test_empty_tasks_and_invalid_concurrency() -> None:
    assert await run_parallel_agents([]) == []
    assert await run_sequential_agents([]) == []

    agent = Agent(model=_mock_model([]))
    with pytest.raises(ValueError, match="max_concurrency"):
        await run_parallel_agents([(agent, "hi")], max_concurrency=0)
    with pytest.raises(ValueError, match="max_concurrency"):
        await run_parallel_agents([(agent, "hi")], max_concurrency=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="explicit input"):
        await run_sequential_agents([agent])


@pytest.mark.asyncio
async def test_parallel_order_preservation_and_concurrency_limit() -> None:
    active = 0
    max_seen = 0
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()
    release = asyncio.Event()

    class TimedRunner:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        async def run(self, inp: Any, **kwargs: Any) -> Any:
            nonlocal active, max_seen
            active += 1
            max_seen = max(max_seen, active)
            try:
                if self.idx == 0:
                    first_entered.set()
                    await release.wait()
                elif self.idx == 1:
                    second_entered.set()
                    await release.wait()
                from slimstack import AgentResult
                from slimstack.types.engine import ModelResponse
                from slimstack.types.messages import Message

                return AgentResult(
                    response=ModelResponse(
                        message=Message(role="assistant", content=f"out:{self.idx}:{inp}")
                    ),
                    messages=(),
                    iterations=1,
                    run_id=f"run-{self.idx}",
                )
            finally:
                active -= 1

    # With max_concurrency=2 and 3 tasks, tasks 0 and 1 run concurrently; task 2 waits.
    tasks = [(TimedRunner(i), f"in-{i}") for i in range(3)]
    fut = asyncio.create_task(run_parallel_agents(tasks, max_concurrency=2))
    await asyncio.wait_for(asyncio.gather(first_entered.wait(), second_entered.wait()), timeout=1.0)
    assert active == 2
    release.set()
    results = await fut

    assert max_seen == 2
    assert [r.content for r in results] == [
        "out:0:in-0",
        "out:1:in-1",
        "out:2:in-2",
    ]
    assert [r.run_id for r in results] == ["run-0", "run-1", "run-2"]


@pytest.mark.asyncio
async def test_parallel_failure_cancels_siblings_and_cancellation_propagates() -> None:
    started = asyncio.Event()
    cancelled_flag = False

    class SlowRunner:
        async def run(self, inp: Any, **kwargs: Any) -> Any:
            nonlocal cancelled_flag
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled_flag = True
                raise

    failing = Agent(
        model=_mock_model([_json_response({"error": {"message": "boom"}}, status=500)])
    )

    with pytest.raises(DelegationError) as exc_info:
        await run_parallel_agents([(SlowRunner(), "wait"), (failing, "fail")])
    assert exc_info.value.agent_name == "agent_1"
    assert cancelled_flag is True

    # Direct cancellation propagates cleanly
    started.clear()
    cancelled_flag = False
    t = asyncio.create_task(run_parallel_agents([(SlowRunner(), "wait")]))
    await started.wait()
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    assert cancelled_flag is True


@pytest.mark.asyncio
async def test_sequential_handoff_structured_output_and_stop_on_failure() -> None:
    class Plan(BaseModel):
        steps: list[str]

    seen_second: list[dict[str, Any]] = []
    a1 = Agent(
        model=_mock_model([_json_response(_text_payload('{"steps": ["a", "b"]}'))]),
        output_type=Plan,
    )
    a2 = Agent(
        model=_mock_model(
            [_json_response(_text_payload("executed a and b"))],
            seen_requests=seen_second,
        ),
    )

    res = await run_sequential_agents([(a1, "make plan"), a2])
    assert len(res) == 2
    assert isinstance(res[0], DelegationResult)
    assert isinstance(res[0].parsed_output, Plan)
    assert res[0].parsed_output.steps == ["a", "b"]
    assert res[1].content == "executed a and b"
    assert json.loads(seen_second[0]["messages"][-1]["content"]) == {"steps": ["a", "b"]}

    # Formatter callable handoff
    a3 = Agent(model=_mock_model([_json_response(_text_payload("step1"))]))
    a4 = Agent(model=_mock_model([_json_response(_text_payload("step2"))]))
    res2 = await run_sequential_agents(
        [
            (a3, "start"),
            (a4, lambda prev: f"follow-up:{prev.content if prev else ''}"),
        ]
    )
    assert [r.content for r in res2] == ["step1", "step2"]

    # Stops on failure (a6 must never run)
    ran_a6 = False

    class Tracker:
        async def run(self, inp: Any, **kwargs: Any) -> Any:
            nonlocal ran_a6
            ran_a6 = True
            return inp

    a5_fail = Agent(
        model=_mock_model([_json_response({"error": {"message": "bad"}}, status=500)])
    )
    with pytest.raises(DelegationError) as exc_info:
        await run_sequential_agents([(a5_fail, "go"), Tracker()])
    assert exc_info.value.agent_name == "agent_0"
    assert ran_a6 is False
