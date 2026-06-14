"""The pre-execution pipeline for a single tool_use block.

Ordered gates: tool lookup -> schema -> semantic validate -> pre-tool hooks
(allow/deny/rewrite) -> permission rules -> execute. Every failure at every
gate becomes an is_error tool_result fed back to the model — never a raised
exception. The model reads the error on its next turn and self-corrects.
"""

from __future__ import annotations

from typing import Any, Sequence

from pydantic import BaseModel, ValidationError

from .guards import DEFAULT_MAX_OUTPUT_CHARS, call_with_timeout, truncate_output
from .hooks import Deny, PreToolHook, Rewrite
from .permissions import PermissionEngine
from .tools import Tool, ToolContext, ToolRegistry
from .types import ToolResultBlock, ToolUseBlock

DEFAULT_HOOK_TIMEOUT_S = 60.0


def _error_result(tool_use_id: str, message: str) -> ToolResultBlock:
    return ToolResultBlock(tool_use_id=tool_use_id, content=message, is_error=True)


def format_validation_error(tool_name: str, err: ValidationError) -> str:
    # WHY a compact loc:msg digest plus a corrective hint: the raw repr buries
    # the fix; the model corrects faster when told exactly which field and why.
    details = "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
        for e in err.errors(include_url=False)
    )
    return (
        f"InputValidationError for tool '{tool_name}': {details}. "
        f"Fix the input to match the tool's input schema and retry the call."
    )


def _parse_and_validate(
    tool: Tool, raw_input: dict[str, Any], ctx: ToolContext
) -> tuple[BaseModel | None, str | None]:
    """Schema gate + semantic gate. Returns (parsed, None) or (None, error)."""
    try:
        parsed = tool.input_model.model_validate(raw_input)
    except ValidationError as err:
        return None, format_validation_error(tool.name, err)
    semantic_error = tool.validate_input(parsed, ctx)
    if semantic_error:
        return None, f"Invalid call to tool '{tool.name}': {semantic_error}"
    return parsed, None


def execute_tool_use(
    block: ToolUseBlock,
    *,
    registry: ToolRegistry,
    hooks: Sequence[PreToolHook] = (),
    permissions: PermissionEngine | None = None,
    ctx: ToolContext,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    hook_timeout_s: float = DEFAULT_HOOK_TIMEOUT_S,
) -> ToolResultBlock:
    """Run one tool_use block through the full gate sequence."""
    # Gate 0 — tool lookup. WHY error-not-raise: a hallucinated tool name is a
    # model mistake, and the correction channel is the next tool_result.
    tool = registry.get(block.name)
    if tool is None:
        available = ", ".join(registry.names()) or "(none)"
        return _error_result(
            block.id,
            f"No such tool available: {block.name}. Available tools: {available}.",
        )

    # Gates 1+2 — schema, then semantic validation. No execution on failure.
    parsed, error = _parse_and_validate(tool, block.input, ctx)
    if error:
        return _error_result(block.id, error)

    # Gate 3 — pre-tool hooks: allow / deny / rewrite.
    tool_input = block.input
    for hook in hooks:
        try:
            decision = call_with_timeout(hook, hook_timeout_s, block.name, tool_input, ctx)
        except Exception:
            # WHY fail-open on hook crash/timeout: a broken hook must not brick
            # the agent — only an explicit Deny blocks (mirrors the source,
            # where hook execution errors are non-blocking).
            continue
        if isinstance(decision, Deny):
            return _error_result(
                block.id, f"Tool call blocked by pre-tool hook: {decision.reason}"
            )
        if isinstance(decision, Rewrite):
            tool_input = decision.new_input
            # WHY re-validate: a hook must not be able to smuggle schema- or
            # semantically-invalid input past the gates.
            parsed, error = _parse_and_validate(tool, tool_input, ctx)
            if error:
                return _error_result(block.id, f"(after hook rewrite) {error}")

    # Gate 4 — permission rules (deny > ask > allow).
    if permissions is not None:
        decision = permissions.decide(block.name, tool_input)
        if decision.behavior == "deny":
            reason = f": {decision.reason}" if decision.reason else ""
            return _error_result(
                block.id, f"Permission denied for tool '{block.name}'{reason}"
            )

    # Execute. WHY broad except: an execution crash is information for the
    # model (retry differently), not a reason to kill the loop.
    assert parsed is not None
    try:
        output = tool.execute(parsed, ctx)
    except Exception as exc:  # noqa: BLE001 — error-as-tool-result by design
        return _error_result(
            block.id, f"Tool '{block.name}' failed during execution: {exc!r}"
        )
    return ToolResultBlock(
        tool_use_id=block.id,
        content=truncate_output(str(output), max_output_chars),
        is_error=False,
    )
