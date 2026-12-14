"""Tests for Phase 10E: Delegation Safety & Execution Limits."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from slimstack import (
    Agent,
    AgentTimeoutError,
    DelegationError,
    DelegationPolicy,
    Model,
    run_parallel_agents,
    run_sequential_agents,
    tool,
)
from slimstack.multi_agent import _get_delegation_context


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


def _tool_payload(calls: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        "id": "chatcmpl-tc",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for cid, name, args in calls
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
    }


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


def test_delegation_policy_validation() -> None:
    p = DelegationPolicy(max_depth=2, max_delegated_tasks=5, run_timeout=10.0)
    assert p.max_depth == 2
    assert p.max_delegated_tasks == 5
    assert p.run_timeout == 10.0

    with pytest.raises(ValidationError):
        DelegationPolicy(max_depth=0)
    with pytest.raises(ValidationError):
        DelegationPolicy(max_delegated_tasks=0)
    with pytest.raises(ValidationError):
        DelegationPolicy(run_timeout=0)
    with pytest.raises(ValidationError):
        DelegationPolicy(max_depth=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DelegationPolicy(run_timeout=float("inf"))


@pytest.mark.asyncio
async def test_max_depth_exact_boundary_and_contextvar_cleanup() -> None:
    assert _get_delegation_context() is None

    leaf = Agent(model=_mock_model([_json_response(_text_payload("leaf"))]))
    mid_tool = leaf.as_tool("leaf", "Leaf.")

    async def call_leaf_from_mid(task: str) -> str:
        return await mid_tool.acall_with_kwargs({"task": task})

    mid = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c2", "leaf", {"task": "go"})])),
                _json_response(_text_payload("mid done")),
            ]
        ),
        tools=[mid_tool],
    )
    mid_as_tool = mid.as_tool("mid", "Mid.")

    # max_depth=1: depth 1 (mid) runs, depth 2 (leaf) raises DelegationError inside mid's tool registry
    # Verify direct nested call with max_depth=1 raises DelegationError
    class NestedRunner:
        async def run(self, inp: Any, **kwargs: Any) -> Any:
            return await mid_tool.acall_with_kwargs({"task": "nested"})

    with pytest.raises(DelegationError, match="Maximum delegation depth \\(1\\)"):
        await run_sequential_agents(
            [(NestedRunner(), "go")],
            policy=DelegationPolicy(max_depth=1),
        )
    assert _get_delegation_context() is None

    # max_depth=2 allows depth 1 -> depth 2
    res = await run_sequential_agents(
        [(mid, "go")],
        policy=DelegationPolicy(max_depth=2),
    )
    assert res[0].content == "mid done"
    assert _get_delegation_context() is None


@pytest.mark.asyncio
async def test_circular_delegation_raises_delegation_error() -> None:
    holder: dict[str, Agent] = {}

    @tool
    async def call_a(task: str) -> str:
        return await holder["a"].as_tool("agent_a", "A.").acall_with_kwargs({"task": task})

    @tool
    async def call_b(task: str) -> str:
        return await holder["b"].as_tool("agent_b", "B.").acall_with_kwargs({"task": task})

    # Direct cycle A -> A
    a_direct = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c1", "call_a", {"task": "x"})])),
                _json_response(_text_payload("caught")),
            ]
        ),
        tools=[call_a],
    )
    holder["a"] = a_direct
    r_direct = await a_direct.run("go")
    assert "Circular delegation detected" in r_direct.messages[-2].content  # type: ignore[operator]
    assert _get_delegation_context() is None

    # Indirect cycle A -> B -> A
    a_ind = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c1", "call_b", {"task": "x"})])),
                _json_response(_text_payload("done")),
            ]
        ),
        tools=[call_b],
    )
    b_ind = Agent(
        model=_mock_model(
            [
                _json_response(_tool_payload([("c2", "call_a", {"task": "y"})])),
                _json_response(_text_payload("b saw cycle")),
            ]
        ),
        tools=[call_a],
    )
    holder["a"] = a_ind
    holder["b"] = b_ind
    r_ind = await a_ind.run("go")
    assert r_ind.response.message.content == "done"
    assert _get_delegation_context() is None


@pytest.mark.asyncio
async def test_parallel_task_budget_and_failed_accounting_and_isolation() -> None:
    ok_runner_calls = 0

    class FastRunner:
        async def run(self, inp: Any, **kwargs: Any) -> Any:
            nonlocal ok_runner_calls
            ok_runner_calls += 1
            from slimstack import AgentResult
            from slimstack.types.engine import ModelResponse
            from slimstack.types.messages import Message

            return AgentResult(
                response=ModelResponse(message=Message(role="assistant", content="ok")),
                messages=(),
                iterations=1,
            )

    policy = DelegationPolicy(max_delegated_tasks=2)
    # 3 tasks with max_delegated_tasks=2 -> 3rd task fails with DelegationError
    with pytest.raises(DelegationError, match="Maximum delegated tasks \\(2\\) exceeded"):
        await run_parallel_agents(
            [(FastRunner(), "1"), (FastRunner(), "2"), (FastRunner(), "3")],
            policy=policy,
        )
    assert ok_runner_calls == 2
    assert _get_delegation_context() is None

    # Independent top-level execution gets its own fresh budget
    res = await run_parallel_agents(
        [(FastRunner(), "a"), (FastRunner(), "b")],
        policy=policy,
    )
    assert len(res) == 2
    assert _get_delegation_context() is None

    # Nested policy with max_delegated_tasks takes effect even if root only set max_depth
    class NestedBudgetCaller:
        async def run(self, inp: Any, **kwargs: Any) -> Any:
            return await run_parallel_agents(
                [(FastRunner(), "x"), (FastRunner(), "y")],
                policy=DelegationPolicy(max_delegated_tasks=1),
            )

    with pytest.raises(DelegationError, match="Maximum delegated tasks \\(1\\) exceeded"):
        await run_sequential_agents(
            [(NestedBudgetCaller(), "go")],
            policy=DelegationPolicy(max_depth=3),
        )
    assert _get_delegation_context() is None


@pytest.mark.asyncio
async def test_deadline_propagation_timeout_and_nested_cancellation() -> None:
    class SlowChild:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.cancelled = False

        async def run(self, inp: Any, **kwargs: Any) -> Any:
            self.started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                self.cancelled = True
                raise

    # 1. Parent policy run_timeout bounds child -> raises AgentTimeoutError (not DelegationError)
    slow1 = SlowChild()
    with pytest.raises(AgentTimeoutError):
        await run_parallel_agents(
            [(slow1, "wait")],
            policy=DelegationPolicy(run_timeout=0.05),
        )
    assert slow1.cancelled is True
    assert _get_delegation_context() is None

    # 2. Nested cancellation propagates cleanly with zero orphaned tasks
    slow2 = SlowChild()
    task = asyncio.create_task(run_parallel_agents([(slow2, "wait")]))
    await slow2.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert slow2.cancelled is True
    assert _get_delegation_context() is None
