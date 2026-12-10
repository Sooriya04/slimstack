"""Tests for Agent execution loop using mocked model and tools."""

import asyncio
import json
from typing import Any

import httpx
import pytest

from slimstack.agents import Agent, AgentResult, run_agent
from slimstack.models import Model, ModelError
from slimstack.tools import ToolRegistry, tool
from slimstack.types import Message


def _make_mock_model(responses: list[dict[str, Any]]) -> Model:
    """Helper to produce a Model backed by a sequence of mock JSON responses."""
    resp_iter = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        try:
            body = next(resp_iter)
        except StopIteration:
            pytest.fail("Mock model received more requests than expected.")
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return Model(model_name="test-model", client=client)


@pytest.mark.asyncio
async def test_agent_ordinary_text_response() -> None:
    mock_responses = [
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "I am here to help!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
        }
    ]
    model = _make_mock_model(mock_responses)
    agent = Agent(model=model)

    result = await agent.run("Hello")
    assert isinstance(result, AgentResult)
    assert result.content == "I am here to help!"
    assert result.iterations == 1
    assert result.max_iterations_reached is False
    assert len(result.messages) == 2
    assert result.messages[0].role == "user"
    assert result.messages[0].content == "Hello"
    assert result.messages[1].role == "assistant"
    assert result.messages[1].content == "I am here to help!"


@pytest.mark.asyncio
async def test_agent_with_system_prompt() -> None:
    mock_responses = [
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "System prompt acknowledged."},
                }
            ]
        }
    ]
    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, system_prompt="You are a helpful assistant.")

    result = await agent.run("Hi")
    assert result.iterations == 1
    assert len(result.messages) == 3
    assert result.messages[0].role == "system"
    assert result.messages[0].content == "You are a helpful assistant."
    assert result.messages[1].role == "user"
    assert result.messages[1].content == "Hi"
    assert result.messages[2].content == "System prompt acknowledged."


@pytest.mark.asyncio
async def test_agent_single_tool_call_and_resolution() -> None:
    mock_responses = [
        # Turn 1: Model requests tool call
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_w_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": json.dumps({"city": "Berlin"}),
                                },
                            }
                        ],
                    }
                }
            ]
        },
        # Turn 2: Model returns final response after receiving tool result
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "The weather in Berlin is 18°C.",
                    }
                }
            ]
        },
    ]

    @tool
    def get_weather(city: str) -> str:
        """Get weather for city."""
        return f"Weather in {city}: 18°C"

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[get_weather])

    result = await agent.run("What is the weather in Berlin?")
    assert result.iterations == 2
    assert result.content == "The weather in Berlin is 18°C."
    assert result.max_iterations_reached is False

    # Check conversation history ordering
    assert len(result.messages) == 4
    assert result.messages[0].role == "user"
    assert result.messages[1].role == "assistant"
    assert result.messages[1].tool_calls is not None
    assert result.messages[1].tool_calls[0].name == "get_weather"

    # Tool result message
    assert result.messages[2].role == "tool"
    assert result.messages[2].tool_call_id == "call_w_1"
    assert "18°C" in (result.messages[2].content or "")

    # Final assistant message
    assert result.messages[3].role == "assistant"
    assert result.messages[3].content == "The weather in Berlin is 18°C."


@pytest.mark.asyncio
async def test_agent_multiple_tool_calls_in_single_turn() -> None:
    mock_responses = [
        # Turn 1: Model requests two tool calls at once
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "fetch_user", "arguments": json.dumps({"user_id": 42})},
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "fetch_role", "arguments": json.dumps({"user_id": 42})},
                            },
                        ],
                    }
                }
            ]
        },
        # Turn 2: Final response
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "User 42 is Alice with role Admin.",
                    }
                }
            ]
        },
    ]

    @tool
    def fetch_user(user_id: int) -> str:
        return "Alice"

    @tool
    def fetch_role(user_id: int) -> str:
        return "Admin"

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[fetch_user, fetch_role])

    result = await agent.run("Lookup user 42")
    assert result.iterations == 2
    assert result.content == "User 42 is Alice with role Admin."

    # History: [user, assistant_with_2_calls, tool_1, tool_2, final_assistant]
    assert len(result.messages) == 5
    assert result.messages[2].role == "tool"
    assert result.messages[2].tool_call_id == "call_1"
    assert result.messages[2].content == "Alice"

    assert result.messages[3].role == "tool"
    assert result.messages[3].tool_call_id == "call_2"
    assert result.messages[3].content == "Admin"


@pytest.mark.asyncio
async def test_agent_multiple_consecutive_tool_turns() -> None:
    mock_responses = [
        # Turn 1: Tool A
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
                                "function": {"name": "step_one", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ]
        },
        # Turn 2: Tool B
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {"name": "step_two", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ]
        },
        # Turn 3: Final response
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Both steps completed."},
                }
            ]
        },
    ]

    @tool
    def step_one() -> str:
        return "result_one"

    @tool
    def step_two() -> str:
        return "result_two"

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[step_one, step_two])

    result = await agent.run("Execute sequential workflow")
    assert result.iterations == 3
    assert result.content == "Both steps completed."
    # [user, ast_1, tool_1, ast_2, tool_2, final_ast] = 6 messages
    assert len(result.messages) == 6


@pytest.mark.asyncio
async def test_agent_tool_failure_recovery() -> None:
    mock_responses = [
        # Turn 1: Calls tool with bad args / causing crash
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c_fail",
                                "type": "function",
                                "function": {"name": "faulty_tool", "arguments": json.dumps({"n": 0})},
                            }
                        ],
                    }
                }
            ]
        },
        # Turn 2: Model receives tool error and explains it gracefully
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "The calculation failed due to division by zero.",
                    }
                }
            ]
        },
    ]

    @tool
    def faulty_tool(n: int) -> float:
        return 100 / n

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[faulty_tool])

    result = await agent.run("Calculate 100 / 0")
    assert result.iterations == 2
    assert "division by zero" in (result.content or "")

    # Tool error was captured in message history without crashing the agent
    tool_msg = result.messages[2]
    assert tool_msg.role == "tool"
    assert "division by zero" in (tool_msg.content or "")


@pytest.mark.asyncio
async def test_agent_preserves_caller_message_list() -> None:
    mock_responses = [
        {"choices": [{"message": {"role": "assistant", "content": "Acknowledged."}}]}
    ]
    model = _make_mock_model(mock_responses)
    agent = Agent(model=model)

    user_messages = [Message(role="user", content="Original input")]
    result = await agent.run(user_messages)

    # Caller list is NOT mutated
    assert len(user_messages) == 1
    assert user_messages[0].content == "Original input"

    # AgentResult contains the appended conversation
    assert len(result.messages) == 2


@pytest.mark.asyncio
async def test_agent_max_iterations_limit() -> None:
    # Model generates infinite tool calls
    infinite_tool_response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c_loop",
                            "type": "function",
                            "function": {"name": "ping", "arguments": "{}"},
                        }
                    ],
                }
            }
        ]
    }
    model = _make_mock_model([infinite_tool_response] * 5)

    @tool
    def ping() -> str:
        return "pong"

    # Set max_iterations to 3
    agent = Agent(model=model, tools=[ping], max_iterations=3)
    result = await agent.run("Loop forever")

    assert result.iterations == 3
    assert result.max_iterations_reached is True
    # The last assistant message was a tool call
    assert result.message.tool_calls is not None


@pytest.mark.asyncio
async def test_run_agent_convenience_helper() -> None:
    mock_responses = [
        {"choices": [{"message": {"role": "assistant", "content": "Done directly."}}]}
    ]
    model = _make_mock_model(mock_responses)

    result = await run_agent(model, "Direct prompt")
    assert result.content == "Done directly."
    assert result.iterations == 1


def test_agent_invalid_max_iterations() -> None:
    model = _make_mock_model([])
    with pytest.raises(ValueError, match="max_iterations must be at least 1"):
        Agent(model=model, max_iterations=0)
    with pytest.raises(ValueError, match="max_iterations must be at least 1"):
        Agent(model=model, max_iterations=-5)


@pytest.mark.asyncio
async def test_agent_empty_history_validation() -> None:
    model = _make_mock_model([])
    agent = Agent(model=model)
    with pytest.raises(ValueError, match="Cannot run agent with empty message history"):
        await agent.run([])


@pytest.mark.asyncio
async def test_agent_empty_history_with_system_prompt() -> None:
    model = _make_mock_model([])
    agent = Agent(model=model, system_prompt="You are a helpful assistant.")
    with pytest.raises(ValueError, match="Cannot run agent with empty message history"):
        await agent.run([])


@pytest.mark.asyncio
async def test_agent_executing_async_tool() -> None:
    mock_responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_async_1",
                                "type": "function",
                                "function": {
                                    "name": "async_lookup",
                                    "arguments": json.dumps({"key": "status"}),
                                },
                            }
                        ],
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Looked up status: operational",
                    }
                }
            ]
        },
    ]
    model = _make_mock_model(mock_responses)

    @tool
    async def async_lookup(key: str) -> str:
        return f"{key}: operational"

    agent = Agent(model=model, tools=[async_lookup])
    result = await agent.run("Check status")
    assert result.content == "Looked up status: operational"
    assert result.iterations == 2
    assert result.messages[2].role == "tool"
    assert result.messages[2].content == "status: operational"


@pytest.mark.asyncio
async def test_agent_does_not_duplicate_existing_system_message() -> None:
    recorded_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(json.loads(request.read()))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Hello!"}}]},
        )

    model = Model(model_name="test-model", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(model=model, system_prompt="Agent")

    history = [
        Message(role="system", content="Caller"),
        Message(role="user", content="Hi"),
    ]
    result = await agent.run(history)

    sent_msgs = recorded_requests[0]["messages"]
    system_msgs = [m for m in sent_msgs if m["role"] == "system"]
    assert len(system_msgs) == 1
    assert system_msgs[0]["content"] == "Caller"
    assert result.messages[0].content == "Caller"


@pytest.mark.asyncio
async def test_agent_payload_omits_empty_tools_and_forwards_kwargs() -> None:
    no_tool_requests: list[dict[str, Any]] = []

    def no_tool_handler(request: httpx.Request) -> httpx.Response:
        no_tool_requests.append(json.loads(request.read()))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    model_no_tools = Model(
        model_name="test-model",
        client=httpx.AsyncClient(transport=httpx.MockTransport(no_tool_handler)),
    )
    agent_no_tools = Agent(model=model_no_tools)
    await agent_no_tools.run("Hi", temperature=0.2)

    assert "tools" not in no_tool_requests[0]
    assert no_tool_requests[0]["temperature"] == 0.2

    tool_requests: list[dict[str, Any]] = []

    def tool_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read())
        tool_requests.append(body)
        if len(tool_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "ping", "arguments": "{}"},
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "done"}}]},
        )

    @tool
    def ping() -> str:
        return "pong"

    model_with_tools = Model(
        model_name="test-model",
        client=httpx.AsyncClient(transport=httpx.MockTransport(tool_handler)),
    )
    agent_with_tools = Agent(model=model_with_tools, tools=[ping])
    await agent_with_tools.run("Ping", temperature=0.2)

    assert len(tool_requests) == 2
    assert all(req["temperature"] == 0.2 for req in tool_requests)
    assert all("tools" in req for req in tool_requests)


@pytest.mark.asyncio
async def test_agent_concurrent_runs_isolated() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read())
        msgs = body["messages"]
        user_text = msgs[0]["content"]
        if len(msgs) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"call_{user_text}",
                                        "type": "function",
                                        "function": {
                                            "name": "echo_async",
                                            "arguments": json.dumps({"tag": user_text}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": f"Final {user_text}"}}]},
        )

    @tool
    async def echo_async(tag: str) -> str:
        await asyncio.sleep(0.02 if tag == "A" else 0.005)
        return f"tool_{tag}"

    model = Model(model_name="test-model", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(model=model, tools=[echo_async])

    res_a, res_b = await asyncio.gather(agent.run("A"), agent.run("B"))

    assert res_a.content == "Final A"
    assert res_a.messages[0].content == "A"
    assert res_a.messages[2].content == "tool_A"

    assert res_b.content == "Final B"
    assert res_b.messages[0].content == "B"
    assert res_b.messages[2].content == "tool_B"


@pytest.mark.asyncio
async def test_agent_max_iterations_one_executes_tool_and_flags_limit() -> None:
    mock_responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "ping", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ]
        }
    ]
    model = _make_mock_model(mock_responses)

    @tool
    def ping() -> str:
        return "pong"

    agent = Agent(model=model, tools=[ping], max_iterations=1)
    result = await agent.run("Ping")

    assert result.iterations == 1
    assert result.max_iterations_reached is True
    assert result.content is None
    assert len(result.messages) == 3
    assert result.messages[-1].role == "tool"
    assert result.messages[-1].content == "pong"


@pytest.mark.asyncio
async def test_agent_recovers_from_unknown_tool_and_invalid_args() -> None:
    mock_responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c_unknown",
                                "type": "function",
                                "function": {"name": "ghost_tool", "arguments": "{}"},
                            },
                            {
                                "id": "c_bad_args",
                                "type": "function",
                                "function": {
                                    "name": "add",
                                    "arguments": json.dumps({"a": "not_int", "b": 2}),
                                },
                            },
                        ],
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Recovered after tool errors.",
                    }
                }
            ]
        },
    ]

    @tool
    def add(a: int, b: int) -> int:
        return a + b

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[add])
    result = await agent.run("Run tools")

    assert result.iterations == 2
    assert result.content == "Recovered after tool errors."
    assert result.messages[2].role == "tool"
    assert result.messages[2].tool_call_id == "c_unknown"
    assert "ghost_tool" in (result.messages[2].content or "")
    assert result.messages[3].role == "tool"
    assert result.messages[3].tool_call_id == "c_bad_args"
    assert "Error" in (result.messages[3].content or "")


@pytest.mark.asyncio
async def test_agent_propagates_model_error_mid_loop() -> None:
    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "c_1",
                                        "type": "function",
                                        "function": {"name": "ping", "arguments": "{}"},
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(500, text="Upstream failure")

    @tool
    def ping() -> str:
        return "pong"

    model = Model(model_name="test-model", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    agent = Agent(model=model, tools=[ping])

    with pytest.raises(ModelError) as exc_info:
        await agent.run("Go")
    assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_agent_parallel_async_tools_and_order_preservation() -> None:
    """Multiple async tools run concurrently, yet tool messages preserve original call order."""
    first_started = asyncio.Event()
    second_done = asyncio.Event()
    completion_order: list[str] = []

    @tool
    async def slow_first(label: str) -> str:
        first_started.set()
        await second_done.wait()
        completion_order.append(label)
        return f"res:{label}"

    @tool
    async def fast_second(label: str) -> str:
        await first_started.wait()
        completion_order.append(label)
        second_done.set()
        return f"res:{label}"

    mock_responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_first",
                                "type": "function",
                                "function": {"name": "slow_first", "arguments": '{"label": "A"}'},
                            },
                            {
                                "id": "call_second",
                                "type": "function",
                                "function": {"name": "fast_second", "arguments": '{"label": "B"}'},
                            },
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"role": "assistant", "content": "done"}}]},
    ]

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[slow_first, fast_second])
    result = await asyncio.wait_for(agent.run("Run both"), timeout=2.0)

    # fast_second finished before slow_first (proving overlap & out-of-order completion)
    assert completion_order == ["B", "A"]
    # History preserves original model-provided tool_calls order and IDs
    assert result.messages[2].role == "tool"
    assert result.messages[2].tool_call_id == "call_first"
    assert result.messages[2].content == "res:A"
    assert result.messages[3].role == "tool"
    assert result.messages[3].tool_call_id == "call_second"
    assert result.messages[3].content == "res:B"


@pytest.mark.asyncio
async def test_agent_multiple_calls_to_same_tool_and_error_isolation() -> None:
    """Duplicate tool names in one turn and isolated failures map to exact tool_call_ids."""
    started = 0
    both_started = asyncio.Event()

    @tool
    async def lookup(key: str) -> str:
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await both_started.wait()
        if key == "bad":
            raise RuntimeError("boom")
        return f"val:{key}"

    mock_responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"key": "k1"}'},
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"key": "bad"}'},
                            },
                            {
                                "id": "call_3",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"key": "k3"}'},
                            },
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"role": "assistant", "content": "recovered"}}]},
    ]

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[lookup])
    result = await asyncio.wait_for(agent.run("Lookup 3"), timeout=2.0)

    assert result.content == "recovered"
    assert [m.tool_call_id for m in result.messages[2:5]] == ["call_1", "call_2", "call_3"]
    assert result.messages[2].content == "val:k1"
    assert "boom" in (result.messages[3].content or "")
    assert result.messages[4].content == "val:k3"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit,expected_max", [(2, 2), (1, 1)])
async def test_agent_max_tool_concurrency_enforcement(limit: int, expected_max: int) -> None:
    """max_tool_concurrency bounds active concurrent tool executions (1 = sequential)."""
    active = 0
    max_active = 0

    @tool
    async def work(item: int) -> int:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        active -= 1
        return item * 10

    tool_calls = [
        {"id": f"c_{i}", "type": "function", "function": {"name": "work", "arguments": json.dumps({"item": i})}}
        for i in range(4)
    ]
    mock_responses = [
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": tool_calls}}]},
        {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
    ]

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[work], max_tool_concurrency=limit)
    result = await agent.run("Go")

    assert max_active == expected_max
    assert [m.content for m in result.messages[2:6]] == ["0", "10", "20", "30"]


@pytest.mark.asyncio
async def test_agent_invalid_max_tool_concurrency_and_run_agent_compat() -> None:
    model = _make_mock_model(
        [{"choices": [{"message": {"role": "assistant", "content": "hi"}}]}]
    )
    with pytest.raises(ValueError, match="max_tool_concurrency"):
        Agent(model=model, max_tool_concurrency=0)
    with pytest.raises(ValueError, match="max_tool_concurrency"):
        Agent(model=model, max_tool_concurrency=-2)
    with pytest.raises(ValueError, match="max_tool_concurrency"):
        await run_agent(model, "Hi", max_tool_concurrency=0)

    # Backward compatibility: run_agent without max_tool_concurrency
    res = await run_agent(model, "Hi")
    assert res.content == "hi"

    # run_agent with explicit max_tool_concurrency
    model2 = _make_mock_model(
        [{"choices": [{"message": {"role": "assistant", "content": "ok"}}]}]
    )
    res2 = await run_agent(model2, "Hi", max_tool_concurrency=2)
    assert res2.content == "ok"


@pytest.mark.asyncio
async def test_agent_cancellation_propagates_during_parallel_tools() -> None:
    started = asyncio.Event()

    @tool
    async def hang() -> str:
        started.set()
        await asyncio.sleep(10)
        return "never"

    mock_responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "hang", "arguments": "{}"}},
                            {"id": "c2", "type": "function", "function": {"name": "hang", "arguments": "{}"}},
                        ],
                    }
                }
            ]
        }
    ]
    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[hang])

    task = asyncio.create_task(agent.run("Cancel me"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_agent_unlimited_concurrency_runs_all_tools_together() -> None:
    """With max_tool_concurrency=None, all tool calls in a turn can run simultaneously."""
    all_started = asyncio.Event()
    started_count = 0

    @tool
    async def peer(idx: int) -> str:
        nonlocal started_count
        started_count += 1
        if started_count == 4:
            all_started.set()
        await all_started.wait()
        return f"p{idx}"

    tool_calls = [
        {"id": f"c_{i}", "type": "function", "function": {"name": "peer", "arguments": json.dumps({"idx": i})}}
        for i in range(4)
    ]
    mock_responses = [
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": tool_calls}}]},
        {"choices": [{"message": {"role": "assistant", "content": "all4"}}]},
    ]
    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[peer], max_tool_concurrency=None)
    result = await asyncio.wait_for(agent.run("Go"), timeout=2.0)
    assert result.content == "all4"
    assert [m.content for m in result.messages[2:6]] == ["p0", "p1", "p2", "p3"]


@pytest.mark.asyncio
async def test_agent_semaphore_released_on_failure_and_across_turns() -> None:
    """Permits are released when tools fail and across repeated multi-turn batches."""
    calls_seen: list[str] = []

    @tool
    async def flaky(tag: str) -> str:
        calls_seen.append(tag)
        if tag.startswith("fail"):
            raise RuntimeError(f"err:{tag}")
        return f"ok:{tag}"

    mock_responses = [
        # Turn 1: 3 calls with max_tool_concurrency=1; first two fail, third must still acquire permit
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "t1_1", "type": "function", "function": {"name": "flaky", "arguments": '{"tag": "fail1"}'}},
                            {"id": "t1_2", "type": "function", "function": {"name": "flaky", "arguments": '{"tag": "fail2"}'}},
                            {"id": "t1_3", "type": "function", "function": {"name": "flaky", "arguments": '{"tag": "pass1"}'}},
                        ],
                    }
                }
            ]
        },
        # Turn 2: another batch to confirm no permit leak across turns
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "t2_1", "type": "function", "function": {"name": "flaky", "arguments": '{"tag": "pass2"}'}},
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"role": "assistant", "content": "done"}}]},
    ]

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[flaky], max_tool_concurrency=1)
    result = await asyncio.wait_for(agent.run("Run batches"), timeout=2.0)

    assert result.content == "done"
    assert calls_seen == ["fail1", "fail2", "pass1", "pass2"]
    assert "err:fail1" in (result.messages[2].content or "")
    assert "err:fail2" in (result.messages[3].content or "")
    assert result.messages[4].content == "ok:pass1"
    assert result.messages[6].content == "ok:pass2"


@pytest.mark.asyncio
async def test_agent_cancellation_with_pending_tasks_leaves_no_orphans_or_corrupt_history() -> None:
    """Cancelling while one task runs and others wait on Semaphore cleans up all tasks and preserves caller history."""
    running_entered = asyncio.Event()
    cleanup_flags: list[str] = []

    @tool
    async def gated(label: str) -> str:
        if label == "first":
            running_entered.set()
        try:
            await asyncio.sleep(10)
            return label
        except asyncio.CancelledError:
            cleanup_flags.append(label)
            raise

    mock_responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "gated", "arguments": '{"label": "first"}'}},
                            {"id": "c2", "type": "function", "function": {"name": "gated", "arguments": '{"label": "second"}'}},
                            {"id": "c3", "type": "function", "function": {"name": "gated", "arguments": '{"label": "third"}'}},
                        ],
                    }
                }
            ]
        }
    ]

    caller_history = [Message(role="user", content="Cancel batch")]
    snapshot = list(caller_history)
    before_tasks = set(asyncio.all_tasks())

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[gated], max_tool_concurrency=1)

    task = asyncio.create_task(agent.run(caller_history))
    await running_entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Let event loop settle one tick and verify no orphaned tasks remain
    await asyncio.sleep(0)
    after_tasks = set(asyncio.all_tasks()) - before_tasks
    assert after_tasks == set()
    assert cleanup_flags == ["first"]
    assert caller_history == snapshot


@pytest.mark.asyncio
async def test_agent_mixed_sync_async_tools_under_concurrency_limit() -> None:
    """Mixed sync (worker thread) and async tools respect max_tool_concurrency."""
    import threading

    lock = threading.Lock()
    active = 0
    max_active = 0

    @tool
    def sync_work(val: int) -> str:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        threading.Event().wait(0.01)
        with lock:
            active -= 1
        return f"s:{val}"

    @tool
    async def async_work(val: int) -> str:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        with lock:
            active -= 1
        return f"a:{val}"

    tool_calls = [
        {"id": "c0", "type": "function", "function": {"name": "sync_work", "arguments": '{"val": 0}'}},
        {"id": "c1", "type": "function", "function": {"name": "async_work", "arguments": '{"val": 1}'}},
        {"id": "c2", "type": "function", "function": {"name": "sync_work", "arguments": '{"val": 2}'}},
        {"id": "c3", "type": "function", "function": {"name": "async_work", "arguments": '{"val": 3}'}},
    ]
    mock_responses = [
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": tool_calls}}]},
        {"choices": [{"message": {"role": "assistant", "content": "mixed_done"}}]},
    ]

    model = _make_mock_model(mock_responses)
    agent = Agent(model=model, tools=[sync_work, async_work], max_tool_concurrency=2)
    result = await asyncio.wait_for(agent.run("Mix"), timeout=2.0)

    assert result.content == "mixed_done"
    assert max_active <= 2
    assert [m.content for m in result.messages[2:6]] == ["s:0", "a:1", "s:2", "a:3"]
