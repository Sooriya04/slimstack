# `slimstack.parsers`

Structured output parsers, `OutputConfig`, and bounded output recovery for SlimStack.

```python
from slimstack import Agent, OutputConfig, PydanticParser
from pydantic import BaseModel

class UserProfile(BaseModel):
    name: str
    age: int

agent = Agent(
    model=model,
    output_config=OutputConfig(
        output_type=UserProfile,
        mode="json_schema",
        strict=True,
        max_retries=2,
    ),
)
result = await agent.run("Extract profile")
profile: UserProfile = result.parsed_output
```

## Available Parsers

- `StrParser` — plain text (optional `strip=True`)
- `JsonParser` — RFC 8259 JSON objects, arrays, and primitives (with Markdown-fence unwrapping)
- `PydanticParser(model)` — JSON parsing + Pydantic v2 `model_validate()`
- `MarkdownParser(required_sections=...)` — Markdown text with optional heading validation
- `XmlParser(root_tag=...)` — `xml.etree.ElementTree.Element` with optional root tag check
- `CsvParser(has_header=True, delimiter=",")` — CSV rows as `list[dict[str, str]]` or `list[list[str]]`
- `ListParser(separator=None)` — newline/bulleted/numbered or delimited `list[str]`
- `BooleanParser`, `NumberParser`, `EnumParser(enum_cls)` — primitive & enum parsers

## Errors & Recovery

- `OutputParserError` (base, `.raw_output`, `.original_error`) → `OutputParseError`, `OutputValidationError`.
- `OutputConfig.max_retries` (default `0`) enables bounded correction attempts in `Agent.run()` without re-executing tools.
