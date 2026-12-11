"""Unit tests for Phase 7A slimstack.parsers foundation."""

from __future__ import annotations

import pytest

from slimstack import (
    JsonParser,
    OutputParseError,
    OutputParser,
    OutputParserError,
    OutputValidationError,
    StrParser,
)
from slimstack.parsers import JsonParser as PkgJsonParser


def test_parser_exports_and_protocol_conformance() -> None:
    assert JsonParser is PkgJsonParser
    assert issubclass(OutputParseError, OutputParserError)
    assert issubclass(OutputValidationError, OutputParserError)
    assert isinstance(StrParser(), OutputParser)
    assert isinstance(JsonParser(), OutputParser)


def test_str_parser_behavior() -> None:
    parser = StrParser()
    assert parser.parse("  hello world  ") == "  hello world  "
    assert parser.parse("") == ""
    assert parser.get_format_instructions() == ""

    stripped = StrParser(strip=True)
    assert stripped.parse("  hello  \n") == "hello"

    with pytest.raises(OutputParseError, match="Expected str"):
        parser.parse(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1, "b": [true, null]}', {"a": 1, "b": [True, None]}),
        ('[1, "two", 3.5]', [1, "two", 3.5]),
        ('"hello"', "hello"),
        ("42", 42),
        ("-3.14", -3.14),
        ("true", True),
        ("false", False),
        ("null", None),
    ],
)
def test_json_parser_objects_arrays_and_primitives(raw: str, expected: object) -> None:
    parser = JsonParser()
    assert parser.parse(raw) == expected


def test_json_parser_markdown_fenced_responses() -> None:
    parser = JsonParser()

    fenced_json = '```json\n{"status": "ok", "count": 3}\n```'
    assert parser.parse(fenced_json) == {"status": "ok", "count": 3}

    fenced_with_prose = 'Here is the result:\n```JSON\n[1, 2, 3]\n```\nHope that helps!'
    assert parser.parse(fenced_with_prose) == [1, 2, 3]

    plain_fence = '```\n{"nested": {"x": true}}\n```'
    assert parser.parse(plain_fence) == {"nested": {"x": True}}

    single_line_fence = '```json {"a": 1}```'
    assert parser.parse(single_line_fence) == {"a": 1}

    assert "JSON" in parser.get_format_instructions()


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   \n\t ",
        "not json at all",
        '{"unclosed": [1, 2',
        "```json\n{invalid}\n```",
        "NaN",
        "Infinity",
        '{"x": NaN}',
    ],
)
def test_json_parser_errors_preserve_raw_output(bad_input: str) -> None:
    parser = JsonParser()
    with pytest.raises(OutputParseError) as exc_info:
        parser.parse(bad_input)
    assert exc_info.value.raw_output == bad_input

    with pytest.raises(OutputParseError, match="Expected str"):
        parser.parse(None)  # type: ignore[arg-type]
