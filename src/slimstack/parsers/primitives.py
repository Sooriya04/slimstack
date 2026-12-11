"""Primitive output parsers (Boolean, Number, Enum) for SlimStack."""

from __future__ import annotations

import math
from enum import Enum
from typing import Generic, TypeVar

from slimstack.parsers.base import OutputParseError, OutputValidationError

EnumT = TypeVar("EnumT", bound=Enum)

_TRUE_LITERALS = frozenset({"true", "yes", "1", "on"})
_FALSE_LITERALS = frozenset({"false", "no", "0", "off"})


class BooleanParser:
    """Parse boolean text values into ``bool``."""

    def parse(self, text: str) -> bool:
        """Parse ``text`` into a Python ``bool``."""
        if not isinstance(text, str):
            raise OutputParseError(f"Expected str output, got {type(text).__name__}.")
        normalized = text.strip().strip("`\"'").strip().casefold()
        if normalized in _TRUE_LITERALS:
            return True
        if normalized in _FALSE_LITERALS:
            return False
        raise OutputParseError(
            f"Cannot parse {text!r} as a boolean.",
            raw_output=text,
        )

    def get_format_instructions(self) -> str:
        """Return boolean formatting instructions."""
        return "Return only 'true' or 'false'."


class NumberParser:
    """Parse numeric text values into ``int`` or ``float``."""

    def __init__(self, *, allow_float: bool = True) -> None:
        self.allow_float = allow_float

    def parse(self, text: str) -> int | float:
        """Parse ``text`` into an ``int`` (or ``float`` when ``allow_float=True``)."""
        if not isinstance(text, str):
            raise OutputParseError(f"Expected str output, got {type(text).__name__}.")
        cleaned = text.strip().strip("`\"'").strip()
        if not cleaned:
            raise OutputParseError("Cannot parse empty output as a number.", raw_output=text)

        try:
            return int(cleaned)
        except ValueError:
            pass

        if not self.allow_float:
            raise OutputParseError(
                f"Cannot parse {text!r} as an integer.",
                raw_output=text,
            )

        try:
            value = float(cleaned)
        except ValueError as exc:
            raise OutputParseError(
                f"Cannot parse {text!r} as a number.",
                raw_output=text,
            ) from exc

        if not math.isfinite(value):
            raise OutputParseError(
                f"Non-finite numeric value is not allowed: {text!r}.",
                raw_output=text,
            )
        return value

    def get_format_instructions(self) -> str:
        """Return numeric formatting instructions."""
        if self.allow_float:
            return "Return only a single number (integer or decimal)."
        return "Return only a single integer."


class EnumParser(Generic[EnumT]):
    """Parse and validate text against a Python ``Enum`` class."""

    def __init__(self, enum_cls: type[EnumT], *, case_sensitive: bool = False) -> None:
        if not (isinstance(enum_cls, type) and issubclass(enum_cls, Enum)):
            raise TypeError(f"enum_cls must be an Enum subclass, got {enum_cls!r}.")
        self.enum_cls = enum_cls
        self.case_sensitive = case_sensitive

    def parse(self, text: str) -> EnumT:
        """Parse ``text`` into a member of ``self.enum_cls``."""
        if not isinstance(text, str):
            raise OutputParseError(f"Expected str output, got {type(text).__name__}.")
        cleaned = text.strip().strip("`\"'").strip()
        if not cleaned:
            raise OutputParseError("Cannot parse empty output as an Enum.", raw_output=text)

        for member in self.enum_cls:
            name = member.name
            val = str(member.value)
            if self.case_sensitive:
                if cleaned == name or cleaned == val:
                    return member
            else:
                if cleaned.casefold() == name.casefold() or cleaned.casefold() == val.casefold():
                    return member

        valid = ", ".join(m.name for m in self.enum_cls)
        raise OutputValidationError(
            f"Invalid {self.enum_cls.__name__} value {text!r}. Expected one of: {valid}.",
            raw_output=text,
        )

    def get_format_instructions(self) -> str:
        """Return enum formatting instructions."""
        valid = ", ".join(str(m.value) for m in self.enum_cls)
        return f"Return exactly one of the following values: {valid}."
