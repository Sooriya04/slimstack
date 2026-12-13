# SlimStack

**The unbloated AI stack.** A minimal, strictly typed, async-first Python library for LLM inference, autonomous agents, structured outputs, RAG, and durable execution.

---

## Why SlimStack?

Most LLM frameworks bury simple workflows under deep class hierarchies, heavy transitive dependencies, and opaque abstractions. SlimStack gives you clean, composable primitives in readable Python with only `httpx`, `pydantic`, and `uuid6` in core—no `langchain*` packages, no vendor SDK lock-in, and no mandatory telemetry servers.

## Core Features

- **OpenAI-Compatible Models & Streaming:** Sync, async, and SSE streaming (`Model`) with configurable `RetryPolicy` (exponential backoff, jitter, `Retry-After`) and timeouts.
- **Autonomous Agents & Parallel Tools:** Async-first `Agent` loop with `@tool` schema reflection, bounded concurrent tool execution, worker-thread offloading for sync tools, and iteration/execution budgets.
- **Structured Output & Recovery:** `OutputConfig` and built-in parsers (`PydanticParser`, `JsonParser`, `MarkdownParser`, `XmlParser`, `CsvParser`, `ListParser`, primitives) with bounded output correction.
- **Human-in-the-Loop (HITL):** Policy-driven tool approval (`ApprovalPolicy`), execution pausing, and resumption with `approve`, `reject`, `edit`, or `cancel` decisions.
- **Checkpointing & Process-Restart Resume:** Versioned `AgentState` and HITL `InterruptedRunState` persistence across `InMemoryCheckpointStore`, `JSONLCheckpointStore`, and `SQLiteCheckpointStore`, with `resume_run()`, `astream_resume_run()`, retention policies, and abandoned-run inspection.
- **Memory & RAG Primitives:** Buffer, window, summary, token-buffer, entity, knowledge-graph, and long-term memory alongside document loaders (`TextLoader`, `MarkdownLoader`, `PDFLoader`), chunkers, embeddings, and vector stores.
- **Observability:** Typed lifecycle events (`AgentStartEvent`, `ModelEndEvent`, `ToolStartEvent`, etc.) via `CallbackHandler` and `contextvars` with zero network I/O in core.

## Installation

```bash
pip install slimstack
```

Requires Python `>=3.10`.

## Quick Start

```python
import asyncio
from slimstack import Agent, Model, SQLiteCheckpointStore, tool

@tool
def get_weather(city: str) -> str:
    return f"24°C and clear in {city}"

async def main() -> None:
    model = Model(model_name="gpt-4o-mini", api_key="...")
    async with SQLiteCheckpointStore("./checkpoints.db") as store:
        agent = Agent(
            model=model,
            tools=[get_weather],
            checkpoint_store=store,
        )
        result = await agent.run("What is the weather in Tokyo?")
        print(result.response.message.content)

asyncio.run(main())
```

## Documentation

- [SDK Overview](docs/sdk/README.md)
- [Agents & HITL](docs/sdk/agents.md)
- [Checkpoints & Recovery](docs/sdk/checkpoints.md)
- [Models & Retries](docs/sdk/models.md)
- [Tools](docs/sdk/tools.md)
- [Messages & Engine Contracts](docs/sdk/messages.md)
- [Loaders & Chunkers](docs/sdk/loaders.md)

## License

MIT — see [LICENSE](LICENSE).
