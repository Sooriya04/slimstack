"""Tests for tool decorator and schema reflection."""

import asyncio
import inspect
from typing import Annotated, Any

import pytest
from pydantic import BaseModel, Field

from slimstack.tools import Tool, ToolError, tool


def test_normal_function_call_and_no_execution_on_decorating() -> None:
    executed = False

    @tool
    def multiply(a: int, b: int) -> int:
        """Multiply two numbers."""
        nonlocal executed
        executed = True
        return a * b

    # Schema inspection must NOT trigger execution
    assert not executed
    assert multiply.schema["function"]["name"] == "multiply"
    assert not executed

    # Direct calling executes as expected
    result = multiply(3, 4)
    assert executed
    assert result == 12


def test_schema_structure_and_docstring_cleaning() -> None:
    @tool
    def search_records(query: str, limit: int = 10) -> list[str]:
        """Search records in database.

        This query fetches matching items based on user criteria.

        Args:
            query: The text to search for.
            limit: Maximum count of results.
        """
        return []

    schema = search_records.schema

    assert schema["type"] == "function"
    assert schema["function"]["name"] == "search_records"

    # Description is cleaned of leading indentation
    expected_desc = (
        "Search records in database.\n\n"
        "This query fetches matching items based on user criteria.\n\n"
        "Args:\n"
        "    query: The text to search for.\n"
        "    limit: Maximum count of results."
    )
    assert search_records.description == expected_desc
    assert schema["function"]["description"] == expected_desc

    params = schema["function"]["parameters"]
    assert params["type"] == "object"
    assert "query" in params["properties"]
    assert "limit" in params["properties"]

    assert params["properties"]["query"]["type"] == "string"
    assert params["properties"]["query"]["description"] == "The text to search for."

    assert params["properties"]["limit"]["type"] == "integer"
    assert params["properties"]["limit"]["default"] == 10
    assert params["properties"]["limit"]["description"] == "Maximum count of results."

    # Required parameters: query is required, limit has default
    assert params["required"] == ["query"]


def test_type_mappings_primitives_and_collections() -> None:
    @tool
    def data_types(
        text: str,
        count: int,
        score: float,
        is_active: bool,
        tags: list[str],
        metadata: dict[str, Any],
    ) -> None:
        pass

    props = data_types.schema["function"]["parameters"]["properties"]
    assert props["text"]["type"] == "string"
    assert props["count"]["type"] == "integer"
    assert props["score"]["type"] == "number"
    assert props["is_active"]["type"] == "boolean"
    assert props["tags"]["type"] == "array"
    assert props["tags"]["items"]["type"] == "string"
    assert props["metadata"]["type"] == "object"


def test_optional_parameters_and_defaults() -> None:
    @tool
    def filter_items(
        category: str,
        prefix: str | None = None,
        offset: int = 0,
        sort: bool = False,
    ) -> None:
        pass

    params = filter_items.schema["function"]["parameters"]
    props = params["properties"]

    assert params["required"] == ["category"]
    assert props["offset"]["default"] == 0
    assert props["sort"]["default"] is False
    assert props["prefix"]["default"] is None


def test_annotated_parameter_descriptions() -> None:
    @tool
    def locate_user(
        ip_addr: Annotated[str, Field(description="The IPv4 or IPv6 address.")],
        mode: Annotated[str, "Resolution speed mode"] = "fast",
    ) -> None:
        pass

    props = locate_user.schema["function"]["parameters"]["properties"]
    assert props["ip_addr"]["description"] == "The IPv4 or IPv6 address."
    assert props["mode"]["description"] == "Resolution speed mode"
    assert props["mode"]["default"] == "fast"


def test_annotated_field_with_signature_default_and_multiple_metadata() -> None:
    @tool
    def configure(
        limit: Annotated[int, Field(gt=0)] = 5,
        retries: Annotated[int, "Max retries", Field(ge=0)] = 3,
        threshold: Annotated[float, Field(le=1.0), "Upper threshold"] = 0.5,
    ) -> None:
        pass

    params = configure.schema["function"]["parameters"]
    props = params["properties"]

    assert "required" not in params or params["required"] == []

    assert props["limit"]["default"] == 5
    assert props["limit"]["exclusiveMinimum"] == 0

    assert props["retries"]["description"] == "Max retries"
    assert props["retries"]["minimum"] == 0
    assert props["retries"]["default"] == 3

    assert props["threshold"]["description"] == "Upper threshold"
    assert props["threshold"]["maximum"] == 1.0
    assert props["threshold"]["default"] == 0.5

    # Validate defaults work during argument validation
    assert configure.validate_arguments({}) == {"limit": 5, "retries": 3, "threshold": 0.5}


def test_nested_pydantic_models() -> None:
    class Coordinate(BaseModel):
        lat: float
        lng: float

    @tool
    def update_location(coord: Coordinate, notes: list[str]) -> str:
        """Update geographic coordinates."""
        return "updated"

    schema = update_location.schema
    params = schema["function"]["parameters"]

    assert "$defs" in params
    assert "Coordinate" in params["$defs"]
    assert params["properties"]["coord"]["$ref"] == "#/$defs/Coordinate"
    assert params["properties"]["notes"]["type"] == "array"


def test_custom_name_and_description_decorator() -> None:
    @tool(name="custom_calculator", description="Performs custom evaluation.")
    def raw_fn(x: int) -> int:
        """Ignored docstring."""
        return x + 1

    assert raw_fn.name == "custom_calculator"
    assert raw_fn.description == "Performs custom evaluation."
    assert raw_fn.schema["function"]["name"] == "custom_calculator"
    assert raw_fn.schema["function"]["description"] == "Performs custom evaluation."
    assert raw_fn(5) == 6


def test_async_function_support() -> None:
    @tool
    async def fetch_async(endpoint: str) -> str:
        """Async data fetcher."""
        await asyncio.sleep(0.01)
        return f"data from {endpoint}"

    assert fetch_async.schema["function"]["name"] == "fetch_async"
    assert inspect.iscoroutinefunction(fetch_async.func)
    result = asyncio.run(fetch_async("https://api.example.com"))
    assert result == "data from https://api.example.com"


def test_invalid_or_unsupported_annotations() -> None:
    class UnsupportedArbitrary:
        pass

    def bad_function(unsupported: UnsupportedArbitrary) -> None:
        pass

    with pytest.raises((ToolError, ValueError)) as exc_info:
        tool(bad_function)

    assert "Failed to generate schema" in str(exc_info.value)


def test_non_callable_target_raises_error() -> None:
    with pytest.raises(ToolError):
        Tool("not_a_callable")  # type: ignore[arg-type]


def test_tool_callable_object_and_partial_support() -> None:
    import functools

    class Multiplier:
        def __call__(self, x: int) -> int:
            return x * 3

    t_callable = tool(Multiplier())
    assert t_callable.name == "Multiplier"
    assert "x" in t_callable.schema["function"]["parameters"]["properties"]
    assert t_callable(5) == 15

    def power(base: int, exp: int = 2) -> int:
        return base ** exp

    t_partial = tool(functools.partial(power, exp=3))
    assert t_partial.name == "power"
    assert "base" in t_partial.schema["function"]["parameters"]["properties"]
    assert t_partial.schema["function"]["parameters"]["properties"]["exp"]["default"] == 3
    assert t_partial(4) == 64



def test_tool_unannotated_variadic_zero_arg_and_parens_decorator() -> None:
    @tool()
    def ping() -> str:
        """Zero-argument tool with empty parens."""
        return "pong"

    ping_params = ping.schema["function"]["parameters"]
    assert ping_params["properties"] == {}
    assert ping() == "pong"

    @tool
    def flexible(x, *args: int, **kwargs: str) -> Any:  # type: ignore[no-untyped-def]
        return x

    flex_params = flexible.schema["function"]["parameters"]
    assert list(flex_params["properties"].keys()) == ["x"]
    assert "args" not in flex_params["properties"]
    assert "kwargs" not in flex_params["properties"]
    assert flexible.validate_arguments({"x": "anything"}) == {"x": "anything"}


@pytest.mark.parametrize(
    ("fn_factory", "expected_desc"),
    [
        (
            "sphinx",
            "Sphinx description.",
        ),
        (
            "numpy",
            "NumPy description.",
        ),
        (
            "google_typed",
            "Typed Google description.",
        ),
        (
            "annotated_override",
            "Annotated wins.",
        ),
    ],
)
def test_docstring_param_styles_and_annotated_precedence(
    fn_factory: str, expected_desc: str
) -> None:
    if fn_factory == "sphinx":
        @tool
        def fn(val: int) -> None:
            """Summary.

            :param val: Sphinx description.
            """

    elif fn_factory == "numpy":
        @tool
        def fn(val: int) -> None:
            """Summary.

            Parameters:
                val: NumPy description.
            """

    elif fn_factory == "google_typed":
        @tool
        def fn(val: int) -> None:
            """Summary.

            Args:
                val (int): Typed Google description.
            """

    else:
        @tool
        def fn(val: Annotated[int, "Annotated wins."]) -> None:
            """Summary.

            Args:
                val: Docstring loses.
            """

    props = fn.schema["function"]["parameters"]["properties"]
    assert props["val"]["description"] == expected_desc


def test_stringified_unresolvable_hint_falls_back_gracefully() -> None:
    def forward_ref_tool(item: "MissingForwardType", count: int = 1) -> str:  # type: ignore[name-defined]  # noqa: F821
        return f"{item}:{count}"

    wrapped = Tool(forward_ref_tool)
    props = wrapped.schema["function"]["parameters"]["properties"]
    assert "item" in props
    assert props["count"]["type"] == "integer"
    assert wrapped.validate_arguments({"item": "ok"}) == {"item": "ok", "count": 1}


def test_callable_instance_and_positional_only_defaults() -> None:
    class Multiplier:
        """Multiply a number by factor."""

        def __call__(self, x: int, factor: int = 2) -> int:
            return x * factor

    callable_tool = Tool(Multiplier(), name="custom")
    props = callable_tool.schema["function"]["parameters"]["properties"]
    assert callable_tool.name == "custom"
    assert props["x"]["type"] == "integer"
    assert props["factor"]["default"] == 2
    assert callable_tool.call_with_kwargs(callable_tool.validate_arguments({"x": 7})) == 14

    def pos_only(a: int = 1, b: int = 2, /) -> tuple[int, int]:
        return (a, b)

    pos_tool = Tool(pos_only)
    validated = pos_tool.validate_arguments({"b": 99})
    assert validated == {"a": 1, "b": 99}
    assert pos_tool.call_with_kwargs(validated) == (1, 99)


def test_annotated_preserves_validators_and_constraints() -> None:
    from annotated_types import Gt
    from pydantic import AfterValidator, ValidationError

    @tool
    def process(
        count: Annotated[int, Gt(0), "Positive count"],
        tag: Annotated[str, AfterValidator(lambda v: v.strip().upper()), Field(description="Tag")],
    ) -> str:
        return f"{tag}:{count}"

    props = process.schema["function"]["parameters"]["properties"]
    assert props["count"]["exclusiveMinimum"] == 0
    assert props["count"]["description"] == "Positive count"
    assert props["tag"]["description"] == "Tag"

    assert process.validate_arguments({"count": 3, "tag": " ok "}) == {"count": 3, "tag": "OK"}

    with pytest.raises(ValidationError):
        process.validate_arguments({"count": 0, "tag": "ok"})
