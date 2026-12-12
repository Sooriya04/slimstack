"""Tests for Phase 8A HITL approval contracts and tool approval metadata."""

from __future__ import annotations

import functools
from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from slimstack import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    ApprovalResponse,
    PendingToolCall,
    Tool,
    ToolRegistry,
    tool,
)
from slimstack.types import ToolCall


def test_tool_requires_approval_default_and_explicit() -> None:
    @tool
    def safe_fn(x: int) -> int:
        return x + 1

    @tool()
    def also_safe(x: int) -> int:
        return x

    @tool(requires_approval=True)
    def dangerous_fn(target: str) -> str:
        return f"deleted:{target}"

    assert safe_fn.requires_approval is False
    assert also_safe.requires_approval is False
    assert dangerous_fn.requires_approval is True
    assert dangerous_fn("tmp") == "deleted:tmp"

    with pytest.raises(TypeError, match="requires_approval"):
        Tool(lambda x: x, requires_approval="yes")  # type: ignore[arg-type]


def test_tool_requires_approval_all_callable_types_and_registry() -> None:
    @tool(name="async_op", requires_approval=True)
    async def async_op(x: int) -> int:
        return x * 2

    class Runner:
        def __call__(self, cmd: str) -> str:
            return cmd

    callable_tool = Tool(Runner(), name="runner", requires_approval=True)

    def base_fn(prefix: str, value: str) -> str:
        return f"{prefix}:{value}"

    partial_tool = tool(functools.partial(base_fn, "p"), name="partial_op", requires_approval=True)

    registry = ToolRegistry([async_op, callable_tool, partial_tool])
    assert registry["async_op"].requires_approval is True
    assert registry.get("runner") is not None
    assert registry.get("runner").requires_approval is True  # type: ignore[union-attr]
    assert registry["partial_op"].requires_approval is True
    assert all(t.requires_approval for t in registry.list_tools())


def test_hitl_contracts_frozen_and_validated() -> None:
    tc = ToolCall(id="call_1", name="delete_file", arguments={"path": "/tmp/a"})
    pending = PendingToolCall(
        tool_call=tc,
        tool_name="delete_file",
        arguments={"path": "/tmp/a"},
        requires_approval=True,
    )
    req = ApprovalRequest(run_id="run_123", iteration=1, pending_calls=[pending])
    assert isinstance(req.pending_calls, tuple)

    resp_approve = ApprovalResponse(tool_call_id="call_1", decision="approve")
    resp_reject = ApprovalResponse(
        tool_call_id="call_1",
        decision="reject",
        reason="Too risky",
    )
    resp_edit = ApprovalResponse(
        tool_call_id="call_1",
        decision="edit",
        modified_arguments={"path": "/tmp/safe"},
        reason="Scoped path",
    )

    assert resp_approve.decision == "approve"
    assert resp_reject.reason == "Too risky"
    assert resp_edit.modified_arguments == {"path": "/tmp/safe"}

    # Frozen immutability
    with pytest.raises(ValidationError):
        pending.requires_approval = False  # type: ignore[misc]
    with pytest.raises(ValidationError):
        req.iteration = 2  # type: ignore[misc]
    with pytest.raises(ValidationError):
        resp_edit.decision = "approve"  # type: ignore[misc]

    # Validation checks
    with pytest.raises(ValidationError):
        ApprovalRequest(run_id="", iteration=1, pending_calls=[pending])
    with pytest.raises(ValidationError):
        ApprovalRequest(run_id="run_1", iteration=0, pending_calls=[pending])
    with pytest.raises(ValidationError):
        ApprovalRequest(run_id="run_1", iteration=1, pending_calls=[])
    resp_cancel = ApprovalResponse(tool_call_id="call_1", decision="cancel")
    assert resp_cancel.decision == "cancel"
    with pytest.raises(ValidationError):
        ApprovalResponse(tool_call_id="call_1", decision="invalid_decision")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="modified_arguments"):
        ApprovalResponse(tool_call_id="call_1", decision="edit")


def test_approval_policy_protocol_and_json_roundtrip() -> None:
    class AlwaysPausePolicy:
        async def evaluate(self, request: ApprovalRequest) -> Sequence[ApprovalResponse] | None:
            return None

    class NotAPolicy:
        pass

    assert isinstance(AlwaysPausePolicy(), ApprovalPolicy)
    assert not isinstance(NotAPolicy(), ApprovalPolicy)

    tc = ToolCall(id="call_9", name="write_db", arguments={"table": "users", "count": 2})
    pending = PendingToolCall(
        tool_call=tc,
        tool_name="write_db",
        arguments={"table": "users", "count": 2},
    )
    req = ApprovalRequest(run_id="run_abc", iteration=2, pending_calls=(pending,))
    req_rt = ApprovalRequest.model_validate_json(req.model_dump_json())
    assert req_rt == req

    decision: ApprovalDecision = "edit"
    resp = ApprovalResponse(
        tool_call_id="call_9",
        decision=decision,
        modified_arguments={"table": "users", "count": 1},
        reason="Limit batch size",
    )
    resp_rt = ApprovalResponse.model_validate_json(resp.model_dump_json())
    assert resp_rt == resp
