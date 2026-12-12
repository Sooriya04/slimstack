"""Lightweight tool decorator and schema reflection for SlimStack."""

from __future__ import annotations

import asyncio
import functools
import inspect
import re
from typing import (
    Annotated,
    Any,
    Callable,
    get_args,
    get_origin,
    get_type_hints,
)

from pydantic import Field, create_model
from pydantic.errors import PydanticSchemaGenerationError
from pydantic.fields import FieldInfo


class ToolError(ValueError):
    """Exception raised when tool schema generation or inspection fails."""


def _parse_docstring_params(doc: str) -> dict[str, str]:
    """Parse parameter descriptions from Google or Sphinx docstrings."""
    param_docs: dict[str, str] = {}
    if not doc:
        return param_docs

    # Sphinx style: :param name: description
    for m in re.finditer(r":param\s+([a-zA-Z_]\w*)\s*:\s*(.+)", doc):
        param_docs[m.group(1)] = m.group(2).strip()

    # Google / NumPy style: indented lines under Args: or Parameters:
    in_args = False
    for line in doc.splitlines():
        if re.match(r"^\s*(Args|Parameters):\s*$", line):
            in_args = True
            continue
        if in_args:
            if line and not line.startswith(" ") and not line.startswith("\t"):
                in_args = False
                continue
            m = re.match(r"^\s+([a-zA-Z_]\w*)\s*(?:\([^)]*\))?\s*:\s*(.+)$", line)
            if m:
                param_docs[m.group(1)] = m.group(2).strip()

    return param_docs


def _resolve_type_hints(target: Any) -> dict[str, Any]:
    """Resolve type hints, falling back per-parameter so one bad hint doesn't wipe others."""
    try:
        return get_type_hints(target, include_extras=True)
    except Exception:
        raw = getattr(target, "__annotations__", None)
        if not isinstance(raw, dict):
            return {}
        func_obj = getattr(target, "__func__", target)
        globalns = getattr(func_obj, "__globals__", {})
        resolved: dict[str, Any] = {}
        for name, ann in raw.items():
            if not isinstance(ann, str):
                resolved[name] = ann
                continue
            try:
                resolved[name] = eval(ann, globalns)  # noqa: S307
            except Exception:
                resolved[name] = Any
        return resolved


class Tool:
    """A callable tool wrapper that reflects an OpenAI-compatible JSON schema."""

    def __init__(
        self,
        func: Callable[..., Any],
        name: str | None = None,
        description: str | None = None,
        *,
        requires_approval: bool = False,
    ) -> None:
        if not callable(func):
            raise ToolError(f"Expected a callable, got {type(func).__name__}")
        if not isinstance(requires_approval, bool):
            raise TypeError("requires_approval must be a bool.")

        functools.update_wrapper(self, func)
        self.func = func
        self.__wrapped__ = func
        self.requires_approval: bool = requires_approval
        if name:
            self.name = name
        elif hasattr(func, "__name__"):
            self.name = func.__name__
        elif isinstance(func, functools.partial) and hasattr(func.func, "__name__"):
            self.name = func.func.__name__
        else:
            self.name = type(func).__name__

        raw_doc = (
            func.__doc__
            or (func.func.__doc__ if isinstance(func, functools.partial) else "")
            or ""
        )
        cleaned_doc = inspect.cleandoc(raw_doc)
        self.description = description if description is not None else cleaned_doc

        sig = inspect.signature(func)
        self.is_async: bool = inspect.iscoroutinefunction(func)
        self._pos_only_names: tuple[str, ...] = tuple(
            name
            for name, p in sig.parameters.items()
            if p.kind == inspect.Parameter.POSITIONAL_ONLY
        )

        self._param_model: Any = None
        self._schema = self._build_schema()

    @property
    def schema(self) -> dict[str, Any]:
        """Return the OpenAI-compatible function calling schema."""
        return self._schema

    def validate_arguments(self, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validate and coerce arguments dictionary using the reflected parameter schema."""
        validated = self._param_model(**(arguments or {}))
        return dict(validated)

    def call_with_kwargs(self, kwargs: dict[str, Any]) -> Any:
        """Call the underlying function, correctly binding positional-only arguments."""
        kw = dict(kwargs)
        args = [kw.pop(name) for name in self._pos_only_names if name in kw]
        return self.func(*args, **kw)

    async def acall_with_kwargs(self, kwargs: dict[str, Any]) -> Any:
        """Call the underlying function asynchronously, supporting both sync and async callables."""
        kw = dict(kwargs)
        args = [kw.pop(name) for name in self._pos_only_names if name in kw]
        if self.is_async:
            return await self.func(*args, **kw)
        return await asyncio.to_thread(self.func, *args, **kw)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.func(*args, **kwargs)

    def _build_schema(self) -> dict[str, Any]:
        try:
            sig = inspect.signature(self.func)
            hint_target = (
                self.func.func
                if isinstance(self.func, functools.partial)
                else (
                    self.func
                    if inspect.isfunction(self.func) or inspect.ismethod(self.func)
                    else getattr(self.func, "__call__", self.func)
                )
            )
            hints = _resolve_type_hints(hint_target)

            doc_params = _parse_docstring_params(self.description)
            fields: dict[str, Any] = {}

            for param_name, param in sig.parameters.items():
                if param_name in ("self", "cls"):
                    continue
                if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue

                ann = hints.get(param_name, Any)
                if ann is inspect.Parameter.empty:
                    ann = Any

                desc = doc_params.get(param_name)
                field_infos: list[FieldInfo] = []

                if get_origin(ann) is Annotated:
                    args = get_args(ann)
                    base_type = args[0]
                    remaining_extras: list[Any] = []
                    for extra in args[1:]:
                        if isinstance(extra, FieldInfo):
                            field_infos.append(extra)
                        elif isinstance(extra, str):
                            desc = extra
                        else:
                            remaining_extras.append(extra)
                    ann = (
                        Annotated[(base_type, *remaining_extras)]  # type: ignore[misc]
                        if remaining_extras
                        else base_type
                    )

                if field_infos:
                    field_info: Any = (
                        field_infos[0]
                        if len(field_infos) == 1
                        else FieldInfo.merge_field_infos(*field_infos)
                    )
                    overrides: dict[str, Any] = {}
                    if field_info.is_required() and param.default is not inspect.Parameter.empty:
                        overrides["default"] = param.default
                    if field_info.description is None and desc is not None:
                        overrides["description"] = desc
                    if overrides:
                        field_info = FieldInfo.merge_field_infos(field_info, **overrides)
                else:
                    if param.default is inspect.Parameter.empty:
                        field_info = Field(description=desc) if desc else ...
                    else:
                        field_info = Field(default=param.default, description=desc) if desc else param.default

                fields[param_name] = (ann, field_info)

            model_name = f"{self.name.capitalize()}Parameters"
            self._param_model = create_model(model_name, **fields)
            parameters = self._param_model.model_json_schema()

            # Clean up top-level title to keep schema standard
            parameters.pop("title", None)

            return {
                "type": "function",
                "function": {
                    "name": self.name,
                    "description": self.description,
                    "parameters": parameters,
                },
            }
        except (PydanticSchemaGenerationError, TypeError, ValueError) as exc:
            raise ToolError(f"Failed to generate schema for tool '{self.name}': {exc}") from exc
        except Exception as exc:
            raise ToolError(f"Unexpected error inspecting tool '{self.name}': {exc}") from exc


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
) -> Any:
    """Decorator to mark a function as a Tool with automatic schema reflection."""
    if func is not None:
        return Tool(
            func,
            name=name,
            description=description,
            requires_approval=requires_approval,
        )

    def decorator(fn: Callable[..., Any]) -> Tool:
        return Tool(
            fn,
            name=name,
            description=description,
            requires_approval=requires_approval,
        )

    return decorator
