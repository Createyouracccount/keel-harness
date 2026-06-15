"""Wire-level types shared by the core, adapters, and tests.

These mirror the Anthropic Messages content-block shape because the two
load-bearing patterns (content-block loop control, invariant repair) are
defined over exactly these blocks. Adapters for other providers translate
to/from this shape at their boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Union

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class TextBlock:
    text: str
    type: Literal["text"] = "text"


@dataclass(frozen=True)
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]
    type: Literal["tool_use"] = "tool_use"


@dataclass(frozen=True)
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"


ContentBlock = Union[TextBlock, ToolUseBlock, ToolResultBlock]


@dataclass
class Message:
    role: Role
    content: list[ContentBlock]


@dataclass
class ModelResponse:
    """One completed model response.

    stop_reason is carried for telemetry only — the harness NEVER branches on
    it (the source analysis found it unreliable for tool_use detection).
    """

    content: list[ContentBlock]
    stop_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSpec:
    """Provider-facing tool declaration (name + description + JSON schema)."""

    name: str
    description: str
    input_schema: dict[str, Any]


# --- neutral tool-choice intent ---------------------------------------------
# WHY an intent type instead of a raw provider dict: each provider spells
# "force a tool" differently (Anthropic {"type":"tool"}, OpenAI
# {"type":"function",...}, Gemini function_calling_config mode=ANY). The core
# and side queries speak intent; adapters translate it at their own boundary.


@dataclass(frozen=True)
class Auto:
    """Model decides whether to call a tool (provider default)."""


@dataclass(frozen=True)
class Required:
    """Model must call some tool, but may choose which."""


@dataclass(frozen=True)
class ForcedTool:
    """Model must call exactly this named tool."""

    name: str


ToolChoice = Union[Auto, Required, ForcedTool]


RunStatus = Literal["completed", "max_turns", "provider_error"]


@dataclass
class RunResult:
    status: RunStatus
    messages: list[Message]
    turns: int
    error: str | None = None

    @property
    def ok(self) -> bool:
        # WHY only 'completed' is ok (I-7): exhaustion / provider error must
        # never read as success. Consumers guard with `if result.ok`, so the
        # I-1/I-7 scar ("treated max-retries-exhausted as done") is structurally
        # hard to write.
        return self.status == "completed"

    @property
    def is_exhausted(self) -> bool:
        """True when the run stopped because it hit the turn ceiling (I-7):
        an explicit non-success terminal state, not a silent completion."""
        return self.status == "max_turns"

    @property
    def last_text(self) -> str:
        """Concatenated text of the final assistant message (the 'answer')."""
        for msg in reversed(self.messages):
            if msg.role == "assistant":
                return "".join(
                    b.text for b in msg.content if isinstance(b, TextBlock)
                )
        return ""


# --- wire serialization helpers (Anthropic Messages JSON) -------------------


def block_to_wire(block: ContentBlock) -> dict[str, Any]:
    # WHY explicit per-type mapping: dataclass asdict() would serialize fine
    # today, but the wire contract must not silently drift with field changes.
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, ToolUseBlock):
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    if isinstance(block, ToolResultBlock):
        return {
            "type": "tool_result",
            "tool_use_id": block.tool_use_id,
            "content": block.content,
            "is_error": block.is_error,
        }
    raise TypeError(f"Unknown content block: {block!r}")


def wire_to_block(data: dict[str, Any]) -> ContentBlock:
    kind = data.get("type")
    if kind == "text":
        return TextBlock(text=data["text"])
    if kind == "tool_use":
        return ToolUseBlock(id=data["id"], name=data["name"], input=data.get("input") or {})
    if kind == "tool_result":
        return ToolResultBlock(
            tool_use_id=data["tool_use_id"],
            content=str(data.get("content", "")),
            is_error=bool(data.get("is_error", False)),
        )
    # WHY skip-not-raise for unknown kinds is NOT done here: silently dropping
    # blocks would corrupt the transcript; adapters filter what they support.
    raise ValueError(f"Unknown wire block type: {kind!r}")


def message_to_wire(msg: Message) -> dict[str, Any]:
    return {"role": msg.role, "content": [block_to_wire(b) for b in msg.content]}
