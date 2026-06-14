"""Shared test tools. extra='forbid' on inputs so hallucinated fields fail the
schema gate (the strictness the gate exists to exploit)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict

from agent_harness import Tool, ToolContext


class EchoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str


class EchoTool(Tool):
    name = "echo"
    description = "Echo a message back."
    input_model = EchoInput

    def __init__(self) -> None:
        self.executions: list[str] = []

    def execute(self, parsed: EchoInput, ctx: ToolContext) -> str:
        self.executions.append(parsed.message)
        return f"echo: {parsed.message}"


class WriteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    content: str


class WriteFileTool(Tool):
    """Semantic-validation demo: enforces read-before-write via ctx.state."""

    name = "write_file"
    description = "Write content to a path (requires the path was read first)."
    input_model = WriteInput

    def __init__(self) -> None:
        self.writes: list[tuple[str, str]] = []

    def validate_input(self, parsed: WriteInput, ctx: ToolContext) -> str | None:
        if parsed.path not in ctx.state.get("read_files", set()):
            return f"File has not been read yet: {parsed.path}. Read it first."
        return None

    def execute(self, parsed: WriteInput, ctx: ToolContext) -> str:
        self.writes.append((parsed.path, parsed.content))
        return f"wrote {parsed.path}"


class FailingTool(Tool):
    name = "explode"
    description = "Always raises."
    input_model = EchoInput

    def execute(self, parsed: EchoInput, ctx: ToolContext) -> str:
        raise RuntimeError("boom")


@pytest.fixture
def echo_tool() -> EchoTool:
    return EchoTool()


@pytest.fixture
def write_tool() -> WriteFileTool:
    return WriteFileTool()
