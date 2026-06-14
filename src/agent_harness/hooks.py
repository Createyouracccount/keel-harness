"""Pre-tool hooks: consumer code that can allow, deny, or rewrite a tool call
before permission evaluation and execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Union

from .tools import ToolContext


@dataclass(frozen=True)
class Allow:
    """Let the call proceed unchanged."""


@dataclass(frozen=True)
class Deny:
    """Block the call; reason is fed back to the model as an is_error result."""

    reason: str


@dataclass(frozen=True)
class Rewrite:
    """Replace the tool input. The rewritten input re-enters the schema and
    semantic gates — a hook must not be able to smuggle invalid input past them."""

    new_input: dict[str, Any]


HookDecision = Union[Allow, Deny, Rewrite]

# (tool_name, tool_input, ctx) -> HookDecision
PreToolHook = Callable[[str, dict[str, Any], ToolContext], HookDecision]
