"""The swappable LLM-provider boundary.

The core depends only on this Protocol; concrete adapters (Bedrock, fakes)
live outside the core's dependency graph.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from .types import Auto, Message, ModelResponse, ToolChoice, ToolSpec


@runtime_checkable
class Provider(Protocol):
    """One completed model call. Sync by design: every ported pattern operates
    on the *finished* response (content-block scan, repair, side queries), so
    streaming buys nothing here and complicates testing.

    tool_choice is the NEUTRAL intent (Auto/Required/ForcedTool); each adapter
    translates it to its provider's wire form. The core never builds a
    provider-specific tool_choice dict."""

    def complete(
        self,
        *,
        messages: Sequence[Message],
        system: str | None = None,
        tools: Sequence[ToolSpec] = (),
        tool_choice: ToolChoice = Auto(),
        max_tokens: int = 4096,
    ) -> ModelResponse: ...
