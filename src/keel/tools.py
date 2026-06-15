"""Tool interface and registry.

A Tool declares its input schema as a Pydantic model (the schema gate),
optionally adds semantic validation, and implements execute(). Both
validation failures and execution exceptions are converted to is_error
tool_results by the pipeline — tools never need to format model-facing errors
for those paths.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable

from pydantic import BaseModel

from .types import ToolSpec


@dataclass
class ToolContext:
    """Mutable bag passed to validators, hooks, and execute().

    Consumers stash whatever cross-tool state they need in `state`
    (e.g. a read-files set to enforce read-before-write).
    """

    state: dict[str, Any] = field(default_factory=dict)


class Tool(ABC):
    """Subclass and set name / description / input_model as class attributes."""

    name: str
    description: str
    input_model: type[BaseModel]

    def validate_input(self, parsed: BaseModel, ctx: ToolContext) -> str | None:
        """Semantic validation beyond the schema. Return an error string to
        reject the call (becomes an is_error tool_result), or None to accept."""
        return None

    @abstractmethod
    def execute(self, parsed: BaseModel, ctx: ToolContext) -> str:
        """Run the tool. Return model-facing output; raise freely — the
        pipeline converts exceptions to is_error results."""

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.input_model.model_json_schema(),
        )


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        # WHY hard-fail on duplicates: two tools under one name means the model
        # sees one schema but may execute the other — a silent wrong-tool bug.
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]
