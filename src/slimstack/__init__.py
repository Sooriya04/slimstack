"""
slimstack: The unbloated AI stack.
Minimal, zero-dependency inference and agent primitives.
"""

from slimstack.agents import Agent, AgentResult, run_agent
from slimstack.loaders import MarkdownLoader, PDFLoader, TextLoader
from slimstack.models import Model, ModelError
from slimstack.tools import Tool, ToolError, ToolRegistry, ToolResult, tool

__version__ = "0.0.1"
__author__ = "Sooriya"

__all__ = [
    "Agent",
    "AgentResult",
    "MarkdownLoader",
    "Model",
    "ModelError",
    "PDFLoader",
    "TextLoader",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "run_agent",
    "tool",
    "__version__",
]
