"""Zero-network test double: a Provider that replays scripted responses.

Ships in the package (not just in tests/) so consumers can test their own
tools/hooks/rules against the real pipeline with zero cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from typing import Any, Sequence

from .types import (
    Auto,
    Message,
    ModelResponse,
    TextBlock,
    ToolChoice,
    ToolSpec,
    ToolUseBlock,
)

_ids = count(1)


def text_response(*texts: str, stop_reason: str | None = "end_turn") -> ModelResponse:
    return ModelResponse(content=[TextBlock(text=t) for t in texts], stop_reason=stop_reason)


def tool_use_response(
    name: str,
    tool_input: dict[str, Any],
    *,
    text: str | None = None,
    block_id: str | None = None,
    # WHY default None: per the ported pattern the harness must not depend on
    # stop_reason, and tests prove that by omitting it entirely.
    stop_reason: str | None = None,
) -> ModelResponse:
    content: list[Any] = [TextBlock(text=text)] if text else []
    content.append(
        ToolUseBlock(id=block_id or f"toolu_{next(_ids):04d}", name=name, input=tool_input)
    )
    return ModelResponse(content=content, stop_reason=stop_reason)


@dataclass
class RecordedCall:
    messages: list[Message]
    system: str | None
    tools: list[ToolSpec]
    tool_choice: ToolChoice
    max_tokens: int


@dataclass
class FakeProvider:
    """Replays `responses` in order; records every request for assertions."""

    responses: list[ModelResponse]
    calls: list[RecordedCall] = field(default_factory=list)

    def complete(
        self,
        *,
        messages: Sequence[Message],
        system: str | None = None,
        tools: Sequence[ToolSpec] = (),
        tool_choice: ToolChoice = Auto(),
        max_tokens: int = 4096,
    ) -> ModelResponse:
        self.calls.append(
            RecordedCall(list(messages), system, list(tools), tool_choice, max_tokens)
        )
        if not self.responses:
            raise AssertionError(
                "FakeProvider exhausted: the harness made more model calls than scripted"
            )
        return self.responses.pop(0)


@dataclass
class ExplodingProvider:
    """Raises on every call — for provider_error path tests."""

    message: str = "simulated outage"

    def complete(self, **_: Any) -> ModelResponse:
        raise ConnectionError(self.message)
