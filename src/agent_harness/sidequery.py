"""Fail-closed forced tool calls for classifier/extractor side-queries.

Force the model to call exactly one tool (provider tool_choice), and if
anything about the response is off — no tool block, wrong tool, schema-invalid
input, or a provider error — return the caller's safe default. Prose from a
forced call is never parsed and never trusted.
"""

from __future__ import annotations

from typing import Sequence, TypeVar, Union

from pydantic import BaseModel, ValidationError

from .provider import Provider
from .types import ForcedTool, Message, TextBlock, ToolSpec, ToolUseBlock

TModel = TypeVar("TModel", bound=BaseModel)
TDefault = TypeVar("TDefault")


def forced_tool_call(
    provider: Provider,
    *,
    prompt: str | Sequence[Message],
    output_model: type[TModel],
    default: TDefault,
    tool_name: str = "emit_result",
    tool_description: str = "Emit the structured result.",
    system: str | None = None,
    max_tokens: int = 1024,
) -> Union[TModel, TDefault]:
    """One-shot structured extraction. Returns a validated output_model
    instance, or `default` on ANY deviation (fail-closed)."""
    messages = (
        [Message(role="user", content=[TextBlock(text=prompt)])]
        if isinstance(prompt, str)
        else list(prompt)
    )
    spec = ToolSpec(
        name=tool_name,
        description=tool_description,
        input_schema=output_model.model_json_schema(),
    )
    try:
        response = provider.complete(
            messages=messages,
            system=system,
            tools=[spec],
            # WHY force the tool via neutral intent: prose is not a parseable
            # contract; ForcedTool makes compliance the model's only easy path,
            # and each adapter renders it in its own wire form.
            tool_choice=ForcedTool(tool_name),
            max_tokens=max_tokens,
        )
    except Exception:
        # WHY swallow provider errors here (and only here): side queries are
        # advisory by contract; the caller's default IS the error handling.
        return default

    block = next(
        (
            b
            for b in response.content
            if isinstance(b, ToolUseBlock) and b.name == tool_name
        ),
        None,
    )
    if block is None:
        return default
    try:
        return output_model.model_validate(block.input)
    except ValidationError:
        return default
