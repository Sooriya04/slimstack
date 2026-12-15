"""Basic RAG Chatbot example using SlimStack.

Usage (OpenAI):
    export OPENAI_API_KEY="sk-..."
    python examples/rag_chatbot.py docs/sdk/checkpoints.md

Usage (Local Ollama):
    export SLIMSTACK_BASE_URL="http://localhost:11434/v1"
    export SLIMSTACK_CHAT_MODEL="llama3.2"
    export SLIMSTACK_EMBED_MODEL="nomic-embed-text"
    export OPENAI_API_KEY="ollama"
    python examples/rag_chatbot.py README.md
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from slimstack import (
    Agent,
    ConversationBufferMemory,
    InMemoryVectorStore,
    MarkdownLoader,
    Model,
    OpenAIEmbeddings,
    RecursiveTextChunker,
    Retrieval,
    RetryPolicy,
    SQLiteCheckpointStore,
    TextLoader,
    tool,
)


async def build_rag_agent(
    doc_paths: list[Path],
    *,
    model: Model,
    embedder: OpenAIEmbeddings,
    checkpoint_store: SQLiteCheckpointStore | None = None,
) -> Agent:
    """Load documents, chunk and index them, and return a streaming RAG Agent."""
    documents = []
    for path in doc_paths:
        loader = MarkdownLoader() if path.suffix.lower() in (".md", ".markdown") else TextLoader()
        documents.extend(loader.load(path))

    chunks = RecursiveTextChunker(chunk_size=600, chunk_overlap=80).chunk(documents)
    retrieval = Retrieval(embedder=embedder, vectorstore=InMemoryVectorStore())
    await retrieval.ingest(chunks)

    @tool
    async def search_knowledge_base(query: str) -> str:
        """Search the indexed documents for passages relevant to the query."""
        hits = await retrieval.search(query, k=4)
        if not hits:
            return "No relevant passages found."
        formatted = []
        for idx, hit in enumerate(hits, start=1):
            source = hit.metadata.get("file_name") or hit.metadata.get("source") or "doc"
            formatted.append(f"[{idx}] ({source}, score={hit.score:.3f})\n{hit.content}")
        return "\n\n".join(formatted)

    return Agent(
        model=model,
        tools=[search_knowledge_base],
        memory=ConversationBufferMemory(),
        checkpoint_store=checkpoint_store,
        system_prompt=(
            "You are a concise assistant. Always call search_knowledge_base before "
            "answering questions about the provided documents, and cite the source."
        ),
        max_iterations=6,
    )


async def main() -> None:
    raw_paths = sys.argv[1:] or ["README.md"]
    doc_paths = [Path(p) for p in raw_paths]

    base_url = os.environ.get("SLIMSTACK_BASE_URL", "https://api.openai.com/v1")
    api_key = os.environ.get("OPENAI_API_KEY")
    chat_model = os.environ.get("SLIMSTACK_CHAT_MODEL", "gpt-4o-mini")
    embed_model = os.environ.get("SLIMSTACK_EMBED_MODEL", "text-embedding-3-small")

    model = Model(
        model_name=chat_model,
        api_key=api_key,
        base_url=base_url,
        retry_policy=RetryPolicy(max_attempts=3),
    )
    embedder = OpenAIEmbeddings(
        model=embed_model,
        api_key=api_key,
        base_url=base_url,
    )

    try:
        async with SQLiteCheckpointStore("./rag_checkpoints.db") as store:
            agent = await build_rag_agent(
                doc_paths,
                model=model,
                embedder=embedder,
                checkpoint_store=store,
            )
            print(f"Indexed {len(doc_paths)} document(s). Type 'exit' to quit.")
            while True:
                user_input = input("\nYou: ").strip()
                if not user_input or user_input.lower() in {"exit", "quit"}:
                    break
                print("Assistant: ", end="", flush=True)
                async for chunk in agent.astream(user_input):
                    if chunk.delta:
                        print(chunk.delta, end="", flush=True)
                print()
    finally:
        await embedder.aclose()
        await model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
