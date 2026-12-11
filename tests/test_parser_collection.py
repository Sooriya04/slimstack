"""Unit tests for Phase 7B parser collection."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from enum import Enum

import pytest
from pydantic import BaseModel, Field

from slimstack.parsers import (
    BooleanParser,
    CsvParser,
    EnumParser,
    ListParser,
    MarkdownParser,
    NumberParser,
    OutputParseError,
    OutputParser,
    OutputValidationError,
    PydanticParser,
    XmlParser,
)


class _Address(BaseModel):
    city: str
    zip_code: str


class _Report(BaseModel):
    title: str
    score: int = Field(ge=0, le=100)
    address: _Address | None = None


class _Color(Enum):
    RED = "red"
    BLUE = "blue"


def test_all_collection_parsers_satisfy_output_parser_protocol() -> None:
    parsers: list[object] = [
        PydanticParser(_Report),
        MarkdownParser(),
        XmlParser(),
        CsvParser(),
        ListParser(),
        BooleanParser(),
        NumberParser(),
        EnumParser(_Color),
    ]
    for parser in parsers:
        assert isinstance(parser, OutputParser)
        assert isinstance(parser.get_format_instructions(), str)


def test_pydantic_parser() -> None:
    parser = PydanticParser(_Report)
    assert parser.parse('{"title": "Q1", "score": 95}') == _Report(title="Q1", score=95)
    assert parser.parse('```json\n{"title": "Q2", "score": 80}\n```') == _Report(title="Q2", score=80)
    nested = parser.parse('{"title": "Q3", "score": 90, "address": {"city": "NYC", "zip_code": "10001"}}')
    assert nested.address == _Address(city="NYC", zip_code="10001")
    assert "title" in parser.get_format_instructions()

    with pytest.raises(OutputParseError):
        parser.parse("not json")

    with pytest.raises(OutputValidationError) as exc_info:
        parser.parse('{"title": "Bad", "score": 150}')
    assert exc_info.value.raw_output == '{"title": "Bad", "score": 150}'

    with pytest.raises(TypeError):
        PydanticParser(dict)  # type: ignore[arg-type]


def test_markdown_parser() -> None:
    basic = MarkdownParser()
    assert basic.parse("  # Title\nBody  ") == "# Title\nBody"

    strict = MarkdownParser(required_sections=["Summary", "Next Steps"])
    md = "# Summary\nAll good.\n## next steps\nShip it."
    assert strict.parse(md) == md
    assert "Summary" in strict.get_format_instructions()

    with pytest.raises(OutputValidationError, match="Next Steps"):
        strict.parse("# Summary\nOnly summary.")

    case_strict = MarkdownParser(required_sections=["Summary"], case_sensitive=True)
    with pytest.raises(OutputValidationError, match="Summary"):
        case_strict.parse("# summary\nLowercase.")


def test_xml_parser() -> None:
    parser = XmlParser(root_tag="report")
    elem = parser.parse('```xml\n<report><item id="1">ok</item></report>\n```')
    assert isinstance(elem, ET.Element)
    assert elem.tag == "report"
    assert elem.find("item").text == "ok"  # type: ignore[union-attr]

    single_line = parser.parse('```xml <report><item id="2">inline</item></report>```')
    assert single_line.tag == "report"
    assert single_line.find("item").text == "inline"  # type: ignore[union-attr]

    with pytest.raises(OutputValidationError, match="Expected XML root tag"):
        parser.parse("<other><item /></other>")

    with pytest.raises(OutputParseError):
        parser.parse("<unclosed>")

    with pytest.raises(OutputParseError):
        parser.parse("   ")


def test_csv_parser() -> None:
    parser = CsvParser()
    rows = parser.parse("```csv\nname,role\nAlice,admin\nBob,user\n```")
    assert rows == [
        {"name": "Alice", "role": "admin"},
        {"name": "Bob", "role": "user"},
    ]

    single_line_rows = parser.parse("```csv name,role\nAlice,admin```")
    assert single_line_rows == [{"name": "Alice", "role": "admin"}]

    no_header = CsvParser(has_header=False, delimiter=";")
    assert no_header.parse("a;b\n1;2") == [["a", "b"], ["1", "2"]]

    with pytest.raises(OutputValidationError, match="column"):
        parser.parse("name,role\nAlice")

    with pytest.raises(OutputParseError):
        parser.parse("   ")


def test_list_parser() -> None:
    parser = ListParser()
    assert parser.parse("- alpha\n* beta\n1. gamma\n2) delta\n") == [
        "alpha",
        "beta",
        "gamma",
        "delta",
    ]

    comma_parser = ListParser(separator=",")
    assert comma_parser.parse("one, two , three") == ["one", "two", "three"]

    with pytest.raises(OutputParseError):
        parser.parse("   \n  ")

    empty_ok = ListParser(allow_empty=True)
    assert empty_ok.parse("   ") == []


def test_boolean_parser() -> None:
    parser = BooleanParser()
    for truthy in ("true", "TRUE", "yes", "1", "`true`"):
        assert parser.parse(truthy) is True
    for falsy in ("false", "False", "no", "0", "'false'"):
        assert parser.parse(falsy) is False

    with pytest.raises(OutputParseError):
        parser.parse("maybe")


def test_number_parser() -> None:
    parser = NumberParser()
    assert parser.parse("42") == 42 and isinstance(parser.parse("42"), int)
    assert parser.parse("-3.5") == -3.5 and isinstance(parser.parse("-3.5"), float)

    int_only = NumberParser(allow_float=False)
    assert int_only.parse("7") == 7
    with pytest.raises(OutputParseError):
        int_only.parse("3.14")

    for bad in ("", "abc", "nan", "inf"):
        with pytest.raises(OutputParseError):
            parser.parse(bad)


def test_enum_parser() -> None:
    parser = EnumParser(_Color)
    assert parser.parse("red") is _Color.RED
    assert parser.parse("BLUE") is _Color.BLUE
    assert parser.parse('"red"') is _Color.RED

    strict = EnumParser(_Color, case_sensitive=True)
    assert strict.parse("RED") is _Color.RED
    with pytest.raises(OutputValidationError):
        strict.parse("Red")

    with pytest.raises(OutputParseError):
        parser.parse("   ")

    with pytest.raises(TypeError):
        EnumParser(str)  # type: ignore[arg-type]
