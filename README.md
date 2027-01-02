# SlimStack

**The unbloated AI stack.** A minimal, strictly typed, async-first Python library for LLM inference, autonomous agents, structured outputs, RAG, and durable execution.

---

## Why SlimStack?

Most LLM frameworks bury simple workflows under deep class hierarchies, heavy transitive dependencies, and opaque abstractions. SlimStack gives you clean, composable primitives in readable Python with only `httpx`, `pydantic`, and `uuid6` in core—no `langchain*` packages, no vendor SDK lock-in, and no mandatory telemetry servers.

Measured in clean Python 3.14.9 virtual environments with `uv`:

| Package | Version | Total installed packages (incl. self) |
| --- | --- | --- |
| `slimstack` | `0.1.0` | **13** (`httpx`, `pydantic`, `uuid6` + 9 transitive) |
| `langchain` | `1.7.1` | **39** (incl. `langgraph`, `langsmith`, `requests`, `httpx2`, `zstandard`, `ormsgpack`, `websockets`) |

Top-level imports in `slimstack` are lazy (PEP 562 `__getattr__`): `import slimstack` takes **59.6 ms** median vs **49.2 ms** for bare `python -c pass` on Python 3.14.9 (5 runs, down from **605.2 ms** eager).

## Core Features

- **OpenAI-Compatible Models & Streaming:** Async (`agenerate()`) and SSE streaming (`astream()`) via `Model` with configurable `RetryPolicy` (exponential backoff, jitter, `Retry-After`) and timeouts.
- **Autonomous Agents & Parallel Tools:** Async-first `Agent` loop with `@tool` schema reflection, bounded concurrent tool execution, worker-thread offloading for sync tools, and iteration/execution budgets.
- **Structured Output & Recovery:** `OutputConfig` and built-in parsers (`PydanticParser`, `JsonParser`, `MarkdownParser`, `XmlParser`, `CsvParser`, `ListParser`, primitives) with bounded output correction.
- **Human-in-the-Loop (HITL):** Policy-driven tool approval (`ApprovalPolicy`), execution pausing, and resumption with `approve`, `reject`, `edit`, or `cancel` decisions.
- **Checkpointing & Process-Restart Resume:** Versioned `AgentState` and HITL `InterruptedRunState` persistence across `InMemoryCheckpointStore`, `JSONLCheckpointStore`, and `SQLiteCheckpointStore`, with `resume_run()`, `astream_resume_run()`, retention policies, and abandoned-run inspection.
- **Memory & RAG Primitives:** Buffer, window, summary, token-buffer, entity, knowledge-graph, and long-term memory alongside document loaders (`TextLoader`, `MarkdownLoader`, and `PDFLoader` via `slimstack[pdf]`), chunkers, embeddings, and vector stores (in-memory in core; Chroma, FAISS, and Qdrant as optional extras, with ID and metadata-filter deletion).
- **Observability:** Typed lifecycle events (`AgentStartEvent`, `ModelEndEvent`, `ToolStartEvent`, etc.) via `CallbackHandler` and `contextvars` with zero network I/O in core.

## Installation

```bash
pip install slimstack
```

Requires Python `>=3.10`. The core install only requires `httpx`, `pydantic`, and `uuid6` (covers `Model`, `Agent`, `Tool`, `TextLoader`, `MarkdownLoader`, chunkers, parsers, memory, `InMemoryVectorStore`, and `InMemory`/`JSONL`/`SQLite` checkpoint stores).

### Optional Extras

Install extras only when you need them:

| Extra | Command | Package | Required for |
| --- | --- | --- | --- |
| `pdf` | `pip install "slimstack[pdf]"` | `pypdf>=7.2.0` | `PDFLoader` |
| `chroma` | `pip install "slimstack[chroma]"` | `chromadb>=1.5.9` | `ChromaVectorStore` |
| `faiss` | `pip install "slimstack[faiss]"` | `faiss-cpu>=1.8.0` | `FAISSVectorStore` |
| `qdrant` | `pip install "slimstack[qdrant]"` | `qdrant-client>=1.9.0` | `QdrantVectorStore` |

You can combine extras, e.g. `pip install "slimstack[pdf,chroma]"`.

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
