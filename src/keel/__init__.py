"""Keel: a portable, fail-closed harness for LLM agent tool-call loops,
re-implementing the enforcement patterns extracted from production
coding-agent harnesses."""

from .harness import Harness
from .hooks import Allow, Deny, HookDecision, PreToolHook, Rewrite
from .permissions import (
    NamePatternRule,
    PermissionDecision,
    PermissionEngine,
    PermissionRule,
)
from .pipeline import execute_tool_use
from .provider import Provider
from .repair import repair_orphan_tool_results
from .sidequery import forced_tool_call
from .tools import Tool, ToolContext, ToolRegistry
from .types import (
    Auto,
    ForcedTool,
    Message,
    ModelResponse,
    Required,
    RunResult,
    TextBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)

__all__ = [
    "Allow",
    "Auto",
    "Deny",
    "ForcedTool",
    "Harness",
    "HookDecision",
    "Message",
    "ModelResponse",
    "NamePatternRule",
    "PermissionDecision",
    "PermissionEngine",
    "PermissionRule",
    "PreToolHook",
    "Provider",
    "Required",
    "Rewrite",
    "RunResult",
    "TextBlock",
    "Tool",
    "ToolChoice",
    "ToolContext",
    "ToolRegistry",
    "ToolResultBlock",
    "ToolSpec",
    "ToolUseBlock",
    "execute_tool_use",
    "forced_tool_call",
    "repair_orphan_tool_results",
]
