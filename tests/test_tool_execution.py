"""Tests for ToolRegistry and tool execution."""

import asyncio
import contextvars
import json
import threading
from typing import Any

from pydantic import BaseModel
import pytest

from slimstack.tools import Tool, ToolError, ToolRegistry, ToolResult, tool
from slimstack.types import ToolCall


def test_registration_lookup_and_membership() -> None:
    registry = ToolRegistry()

    @tool
    def add(a: int, b: int) -> int:
        return a + b

    def greet(name: str) -> str:
        return f"Hello, {name}"

    registry.register(add)
    registry.register(greet)  # auto-wrapped

    assert len(registry) == 2
    assert "add" in registry
    assert "greet" in registry
    assert "missing" not in registry

    assert registry.get("add") is not None
    assert registry.get("add").name == "add"  # type: ignore[union-attr]
    assert registry["greet"].name == "greet"
    assert registry.get("missing") is None

    with pytest.raises(KeyError):
        _ = registry["missing"]


def test_duplicate_registration_behavior() -> None:
    registry = ToolRegistry()

    @tool
    def fetch() -> str:
        return "first"

    registry.register(fetch)

    # Re-registering with same name raises ToolError by default
    @tool(name="fetch")
    def fetch_replacement() -> str:
        return "second"

    with pytest.raises(ToolError) as exc_info:
        registry.register(fetch_replacement)
    assert "already registered" in str(exc_info.value)

    # Re-registering with override=True succeeds
    registry.register(fetch_replacement, override=True)
    assert len(registry) == 1
    assert registry["fetch"]() == "second"

    # Registering via decorator syntax without arguments
    @registry.register
    def bare_decorated(x: int) -> int:
        return x * 2

    assert "bare_decorated" in registry
    assert registry["bare_decorated"](5) == 10

    # Registering via decorator syntax with keyword arguments (override=True)
    with pytest.raises(ToolError):
        @registry.register
        def bare_decorated(x: int) -> int:  # noqa: F811
            return x * 3

    @registry.register(override=True)
    def bare_decorated(x: int) -> int:  # noqa: F811
        return x * 4

    assert registry["bare_decorated"](5) == 20

    assert registry["fetch"]() == "second"


def test_get_schemas() -> None:
    @tool
    def search(query: str, limit: int = 5) -> list[str]:
        """Search items."""
        return []

    registry = ToolRegistry([search])
    schemas = registry.get_schemas()

    assert len(schemas) == 1
    assert schemas[0]["type"] == "function"
    assert schemas[0]["function"]["name"] == "search"
    assert "query" in schemas[0]["function"]["parameters"]["properties"]


def test_successful_execution_and_message_conversion() -> None:
    @tool
    def multiply(x: int, y: int = 2) -> int:
        """Multiply numbers."""
        return x * y

    registry = ToolRegistry([multiply])
    call = ToolCall(id="call_mult_1", name="multiply", arguments={"x": 6, "y": 7})

    result = registry.execute(call)
    assert isinstance(result, ToolResult)
    assert result.success is True
    assert result.error is None
    assert result.tool_call_id == "call_mult_1"
    assert result.name == "multiply"
    assert result.content == "42"
    assert result.raw_output == 42

    # Conversion to SlimStack Message
    msg = result.to_message()
    assert msg.role == "tool"
    assert msg.content == "42"
    assert msg.tool_call_id == "call_mult_1"

    # execute_to_message convenience method
    msg2 = registry.execute_to_message(call)
    assert msg2.content == "42"
    assert msg2.tool_call_id == "call_mult_1"


def test_argument_validation_missing_required_parameter() -> None:
    @tool
    def divide(a: float, b: float) -> float:
        return a / b

    registry = ToolRegistry([divide])
    call = ToolCall(id="call_div_1", name="divide", arguments={"a": 10.0})  # missing b

    result = registry.execute(call)
    assert result.success is False
    assert result.error is not None
    assert "b" in result.error
    assert result.raw_output is None
    assert "Error: Invalid arguments" in result.content

    # Calling workflow must not crash, and message can be returned to model
    msg = result.to_message()
    assert msg.role == "tool"
    assert "Error" in (msg.content or "")


def test_argument_validation_invalid_type() -> None:
    @tool
    def parse_age(age: int) -> str:
        return f"Age: {age}"

    registry = ToolRegistry([parse_age])
    call = ToolCall(id="call_age_1", name="parse_age", arguments={"age": "not-an-integer"})

    result = registry.execute(call)
    assert result.success is False
    assert result.error is not None
    assert "Input should be a valid integer" in result.error


def test_unknown_tool_execution() -> None:
    registry = ToolRegistry()
    call = ToolCall(id="call_missing_1", name="unregistered_tool", arguments={})

    result = registry.execute(call)
    assert result.success is False
    assert result.error == "Error: Tool 'unregistered_tool' is not registered."
    assert "is not registered" in result.content


def test_function_exception_handling_preserves_debug_info() -> None:
    @tool
    def unstable_tool(n: int) -> float:
        """Divide 100 by n."""
        return 100 / n

    registry = ToolRegistry([unstable_tool])
    call = ToolCall(id="call_zero_1", name="unstable_tool", arguments={"n": 0})

    result = registry.execute(call)
    assert result.success is False
    assert "division by zero" in str(result.error)
    assert "Error executing tool 'unstable_tool': division by zero" in result.content
    assert result.raw_output is None


def test_output_formatting_types() -> None:
    @tool
    def return_dict() -> dict[str, Any]:
        return {"status": "ok", "count": 3}

    @tool
    def return_none() -> None:
        return None

    registry = ToolRegistry([return_dict, return_none])

    r_dict = registry.execute(ToolCall(id="c1", name="return_dict", arguments={}))
    assert r_dict.success is True
    assert json.loads(r_dict.content) == {"status": "ok", "count": 3}
    assert r_dict.raw_output == {"status": "ok", "count": 3}

    r_none = registry.execute(ToolCall(id="c2", name="return_none", arguments={}))
    assert r_none.success is True
    assert r_none.content == ""
    assert r_none.raw_output is None


@pytest.mark.asyncio
async def test_async_tool_execution_safety_and_aexecute() -> None:
    registry = ToolRegistry()

    @registry.register
    async def async_greet(name: str) -> str:
        return f"async hello {name}"

    call = ToolCall(id="call_async", name="async_greet", arguments={"name": "Alice"})

    # 1. Synchronous execute() must fail cleanly without unawaited warning
    sync_result = registry.execute(call)
    assert sync_result.success is False
    assert "asynchronous and cannot be executed synchronously" in sync_result.content

    # 2. Asynchronous aexecute() succeeds
    async_result = await registry.aexecute(call)
    assert async_result.success is True
    assert async_result.content == "async hello Alice"

    # 3. aexecute_to_message() produces Message
    msg = await registry.aexecute_to_message(call)
    assert msg.role == "tool"
    assert msg.content == "async hello Alice"
    assert msg.tool_call_id == "call_async"


def test_positional_only_tool_parameters() -> None:
    registry = ToolRegistry()

    @registry.register
    def add_pos(a: int, /, b: int = 10) -> int:
        return a + b

    call = ToolCall(id="call_pos", name="add_pos", arguments={"a": 5, "b": 15})
    res = registry.execute(call)
    assert res.success is True
    assert res.content == "20"


def test_pydantic_model_output_formatting() -> None:
    registry = ToolRegistry()

    class UserProfile(BaseModel):
        user_id: int
        username: str

    @registry.register
    def get_user(uid: int) -> UserProfile:
        return UserProfile(user_id=uid, username="lois")

    call = ToolCall(id="call_model", name="get_user", arguments={"uid": 42})
    res = registry.execute(call)
    assert res.success is True
    assert json.loads(res.content) == {"user_id": 42, "username": "lois"}


@pytest.mark.asyncio
async def test_aexecute_sync_unknown_invalid_and_exception() -> None:
    @tool
    def sync_echo(text: str) -> str:
        return f"sync:{text}"

    @tool
    async def async_fail(x: int) -> int:
        raise RuntimeError("async boom")

    registry = ToolRegistry([sync_echo, async_fail])

    # 1. Sync tool executed via aexecute
    res_sync = await registry.aexecute(ToolCall(id="c1", name="sync_echo", arguments={"text": "hi"}))
    assert res_sync.success is True
    assert res_sync.content == "sync:hi"

    # 2. Unknown tool via aexecute
    res_unknown = await registry.aexecute(ToolCall(id="c2", name="nope", arguments={}))
    assert res_unknown.success is False
    assert "is not registered" in res_unknown.content

    # 3. Invalid args via aexecute
    res_invalid = await registry.aexecute(ToolCall(id="c3", name="async_fail", arguments={"x": "bad"}))
    assert res_invalid.success is False
    assert "Error: Invalid arguments" in res_invalid.content

    # 4. Async tool exception via aexecute
    res_err = await registry.aexecute(ToolCall(id="c4", name="async_fail", arguments={"x": 1}))
    assert res_err.success is False
    assert "async boom" in (res_err.error or "")
    assert "Error executing tool 'async_fail'" in res_err.content


def test_output_formatting_falsy_and_circular() -> None:
    @tool
    def ret_zero() -> int:
        return 0

    @tool
    def ret_false() -> bool:
        return False

    @tool
    def ret_empty_str() -> str:
        return ""

    @tool
    def ret_circular() -> dict[str, Any]:
        d: dict[str, Any] = {}
        d["self"] = d
        return d

    registry = ToolRegistry([ret_zero, ret_false, ret_empty_str, ret_circular])

    assert registry.execute(ToolCall(id="c0", name="ret_zero", arguments={})).content == "0"
    assert registry.execute(ToolCall(id="c1", name="ret_false", arguments={})).content == "false"
    assert registry.execute(ToolCall(id="c2", name="ret_empty_str", arguments={})).content == ""

    res_circ = registry.execute(ToolCall(id="c3", name="ret_circular", arguments={}))
    assert res_circ.success is True
    assert res_circ.content == str(res_circ.raw_output)


def test_extra_hallucinated_arguments_ignored() -> None:
    @tool
    def greet(name: str) -> str:
        return f"Hello, {name}!"

    registry = ToolRegistry([greet])
    call = ToolCall(
        id="c_extra",
        name="greet",
        arguments={"name": "Bob", "hallucinated": 123, "extra_flag": True},
    )
    res = registry.execute(call)
    assert res.success is True
    assert res.content == "Hello, Bob!"


def test_registry_init_duplicate_raises_and_list_tools() -> None:
    @tool
    def alpha() -> str:
        return "a"

    @tool(name="alpha")
    def alpha_dup() -> str:
        return "a2"

    @tool
    def beta() -> str:
        return "b"

    with pytest.raises(ToolError, match="already registered"):
        ToolRegistry([alpha, alpha_dup])

    registry = ToolRegistry([alpha, beta])
    listed = registry.list_tools()
    assert listed == [alpha, beta]


def test_tool_execution_with_nested_pydantic_model() -> None:
    class Location(BaseModel):
        lat: float
        lng: float
        label: str = "default"

    @tool
    def record_location(loc: Location) -> str:
        assert isinstance(loc, Location)
        return f"Recorded {loc.label} at ({loc.lat}, {loc.lng})"

    registry = ToolRegistry([record_location])
    call = ToolCall(
        id="c_loc",
        name="record_location",
        arguments={"loc": {"lat": 52.52, "lng": 13.405, "label": "Berlin"}},
    )
    res = registry.execute(call)
    assert res.success is True
    assert res.content == "Recorded Berlin at (52.52, 13.405)"
    assert res.raw_output == "Recorded Berlin at (52.52, 13.405)"


@pytest.mark.asyncio
async def test_aexecute_offloads_sync_tool_to_worker_thread_and_preserves_contextvars() -> None:
    """Sync tools run via asyncio.to_thread with args, return value, and contextvars preserved."""
    trace_id: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="unset")
    loop_thread_id = threading.get_ident()
    observed: dict[str, Any] = {}

    @tool
    def sync_pos(a: int, /, b: str = "x") -> dict[str, Any]:
        observed["thread_id"] = threading.get_ident()
        observed["trace_id"] = trace_id.get()
        return {"a": a, "b": b}

    registry = ToolRegistry([sync_pos])
    token = trace_id.set("req-123")
    try:
        res = await registry.aexecute(
            ToolCall(id="c_sync", name="sync_pos", arguments={"a": 7, "b": "ok"})
        )
    finally:
        trace_id.reset(token)

    assert res.success is True
    assert res.raw_output == {"a": 7, "b": "ok"}
    assert observed["thread_id"] != loop_thread_id
    assert observed["trace_id"] == "req-123"

    # Synchronous execute() still runs on the caller thread
    sync_res = registry.execute(ToolCall(id="c_sync_direct", name="sync_pos", arguments={"a": 3}))
    assert sync_res.success is True
    assert observed["thread_id"] == loop_thread_id


@pytest.mark.asyncio
async def test_aexecute_blocking_sync_tools_run_concurrently_without_blocking_loop() -> None:
    """Two blocking sync tools rendezvous via threading.Barrier while event loop stays responsive."""
    barrier = threading.Barrier(2, timeout=2.0)

    @tool
    def blocking_sync(label: str) -> str:
        barrier.wait()
        return f"done:{label}"

    @tool
    async def async_ping() -> str:
        await asyncio.sleep(0)
        return "pong"

    registry = ToolRegistry([blocking_sync, async_ping])

    r1, r2, r3 = await asyncio.wait_for(
        asyncio.gather(
            registry.aexecute(ToolCall(id="c1", name="blocking_sync", arguments={"label": "1"})),
            registry.aexecute(ToolCall(id="c2", name="blocking_sync", arguments={"label": "2"})),
            registry.aexecute(ToolCall(id="c3", name="async_ping", arguments={})),
        ),
        timeout=2.0,
    )

    assert r1.success is True and r1.content == "done:1"
    assert r2.success is True and r2.content == "done:2"
    assert r3.success is True and r3.content == "pong"


@pytest.mark.asyncio
async def test_aexecute_mixed_sync_and_async_concurrency() -> None:
    """A blocking sync tool waiting on an async tool does not deadlock the event loop."""
    sync_entered = threading.Event()
    async_ran = threading.Event()

    @tool
    def wait_for_async() -> str:
        sync_entered.set()
        assert async_ran.wait(timeout=2.0), "Async tool was blocked by sync tool"
        return "sync_ok"

    @tool
    async def trigger_from_loop() -> str:
        while not sync_entered.is_set():
            await asyncio.sleep(0)
        async_ran.set()
        return "async_ok"

    registry = ToolRegistry([wait_for_async, trigger_from_loop])
    res_sync, res_async = await asyncio.wait_for(
        asyncio.gather(
            registry.aexecute(ToolCall(id="cs", name="wait_for_async", arguments={})),
            registry.aexecute(ToolCall(id="ca", name="trigger_from_loop", arguments={})),
        ),
        timeout=2.0,
    )

    assert res_sync.success is True and res_sync.content == "sync_ok"
    assert res_async.success is True and res_async.content == "async_ok"


@pytest.mark.asyncio
async def test_aexecute_sync_worker_exception_isolated_in_tool_result() -> None:
    """Exceptions raised in a worker thread are caught and formatted into ToolResult."""

    @tool
    def explode() -> str:
        raise ValueError("worker failure")

    registry = ToolRegistry([explode])
    res = await registry.aexecute(ToolCall(id="c_err", name="explode", arguments={}))
    assert res.success is False
    assert res.error == "worker failure"
    assert "Error executing tool 'explode': worker failure" == res.content


@pytest.mark.asyncio
async def test_aexecute_sync_cancellation_propagates() -> None:
    """Cancelling an awaiting sync tool task raises CancelledError without swallowing it."""
    started = threading.Event()
    release = threading.Event()

    @tool
    def slow_sync() -> str:
        started.set()
        release.wait(timeout=2.0)
        return "finished"

    registry = ToolRegistry([slow_sync])
    task = asyncio.create_task(
        registry.aexecute(ToolCall(id="c_cancel", name="slow_sync", arguments={}))
    )

    while not started.is_set():
        await asyncio.sleep(0)

    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()

