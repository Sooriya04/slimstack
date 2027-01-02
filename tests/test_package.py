"""Smoke tests for the slimstack package exports."""

import slimstack


def test_version_and_exports() -> None:
    assert slimstack.__version__ == "0.1.0"
    assert "Model" in slimstack.__all__
    assert "ModelError" in slimstack.__all__
    assert "Tool" in slimstack.__all__
    assert "ToolError" in slimstack.__all__
    assert "ToolRegistry" in slimstack.__all__
    assert "ToolResult" in slimstack.__all__
    assert "TextLoader" in slimstack.__all__
    assert "MarkdownLoader" in slimstack.__all__
    assert "PDFLoader" in slimstack.__all__
    assert "Agent" in slimstack.__all__
    assert "AgentResult" in slimstack.__all__
    assert "run_agent" in slimstack.__all__
    assert "tool" in slimstack.__all__
    assert "__version__" in slimstack.__all__
    assert slimstack.Model is not None
    assert slimstack.Agent is not None
    assert slimstack.run_agent is not None
    assert slimstack.TextLoader is not None
    assert slimstack.MarkdownLoader is not None
    assert slimstack.PDFLoader is not None
    assert slimstack.tool is not None
    assert slimstack.ToolRegistry is not None
    assert issubclass(slimstack.ModelError, Exception)
    assert issubclass(slimstack.ToolError, ValueError)
    for name in (
        "Message",
        "ToolCall",
        "ToolCallDelta",
        "Role",
        "ModelResponse",
        "StreamChunk",
        "Usage",
        "CallbackLike",
        "LifecycleEvent",
    ):
        assert name in slimstack.__all__
        assert getattr(slimstack, name) is not None


def test_loaders_package_exports() -> None:
    import slimstack.loaders as loaders
    from slimstack.loaders import MarkdownLoader, PDFLoader, TextLoader

    assert loaders.__all__ == ["MarkdownLoader", "PDFLoader", "TextLoader"]
    assert TextLoader is slimstack.TextLoader
    assert MarkdownLoader is slimstack.MarkdownLoader
    assert PDFLoader is slimstack.PDFLoader


def test_lazy_exports_and_unknown_attr() -> None:
    import pytest

    exported_dir = set(dir(slimstack))
    for name in slimstack.__all__:
        assert name in exported_dir
        assert hasattr(slimstack, name)
    with pytest.raises(AttributeError):
        _ = slimstack.does_not_exist_export  # type: ignore[attr-defined]
