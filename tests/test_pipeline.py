"""Pattern 4: the ordered pipeline — hooks (allow/deny/rewrite) and permission
rules (deny > ask > allow), each producing model-readable errors."""

from __future__ import annotations

import time

from agent_harness import (
    Allow,
    Deny,
    NamePatternRule,
    PermissionEngine,
    Rewrite,
    ToolContext,
    ToolRegistry,
    execute_tool_use,
)
from agent_harness.types import ToolUseBlock


def _block(name="echo", tool_input=None, block_id="tu_1"):
    return ToolUseBlock(id=block_id, name=name, input=tool_input or {"message": "hi"})


def _run(echo_tool, *, hooks=(), permissions=None, block=None, hook_timeout_s=60.0):
    return execute_tool_use(
        block or _block(),
        registry=ToolRegistry([echo_tool]),
        hooks=hooks,
        permissions=permissions,
        ctx=ToolContext(),
        hook_timeout_s=hook_timeout_s,
    )


# --- hooks -------------------------------------------------------------------


def test_hook_deny_blocks_with_reason(echo_tool):
    tr = _run(echo_tool, hooks=[lambda name, inp, ctx: Deny("not on Fridays")])
    assert tr.is_error is True
    assert "blocked by pre-tool hook" in tr.content
    assert "not on Fridays" in tr.content
    assert echo_tool.executions == []


def test_hook_rewrite_changes_executed_input(echo_tool):
    tr = _run(
        echo_tool,
        hooks=[lambda name, inp, ctx: Rewrite({"message": "rewritten"})],
    )
    assert tr.is_error is False
    assert echo_tool.executions == ["rewritten"]


def test_hook_rewrite_reenters_schema_gate(echo_tool):
    # A hook must not be able to smuggle invalid input past validation.
    tr = _run(echo_tool, hooks=[lambda name, inp, ctx: Rewrite({"bad": 1})])
    assert tr.is_error is True
    assert "after hook rewrite" in tr.content
    assert echo_tool.executions == []


def test_hook_crash_is_fail_open(echo_tool):
    def broken_hook(name, inp, ctx):
        raise ValueError("hook bug")

    tr = _run(echo_tool, hooks=[broken_hook])
    assert tr.is_error is False  # only an explicit Deny blocks
    assert echo_tool.executions == ["hi"]


def test_hook_timeout_is_fail_open(echo_tool):
    def slow_hook(name, inp, ctx):
        time.sleep(0.5)
        return Deny("too late to matter")

    tr = _run(echo_tool, hooks=[slow_hook], hook_timeout_s=0.05)
    assert tr.is_error is False
    assert echo_tool.executions == ["hi"]


def test_allow_hook_is_passthrough(echo_tool):
    tr = _run(echo_tool, hooks=[lambda name, inp, ctx: Allow()])
    assert tr.is_error is False


# --- permissions -------------------------------------------------------------


def test_permission_deny_rule(echo_tool):
    engine = PermissionEngine([NamePatternRule("echo", "deny")])
    tr = _run(echo_tool, permissions=engine)
    assert tr.is_error is True
    assert "Permission denied for tool 'echo'" in tr.content
    assert echo_tool.executions == []


def test_deny_beats_allow_regardless_of_order(echo_tool):
    engine = PermissionEngine(
        [NamePatternRule("e*", "allow"), NamePatternRule("echo", "deny")]
    )
    assert _run(echo_tool, permissions=engine).is_error is True


def test_ask_without_handler_fails_closed(echo_tool):
    engine = PermissionEngine([NamePatternRule("echo", "ask")])
    tr = _run(echo_tool, permissions=engine)
    assert tr.is_error is True
    assert "no approval handler" in tr.content


def test_ask_handler_decides(echo_tool):
    approve = PermissionEngine(
        [NamePatternRule("echo", "ask")], ask_handler=lambda name, inp: True
    )
    assert _run(echo_tool, permissions=approve).is_error is False

    refuse = PermissionEngine(
        [NamePatternRule("echo", "ask")], ask_handler=lambda name, inp: False
    )
    tr = _run(echo_tool, permissions=refuse)
    assert tr.is_error is True
    assert "refused" in tr.content


def test_default_deny_engine(echo_tool):
    engine = PermissionEngine(default="deny")
    tr = _run(echo_tool, permissions=engine)
    assert tr.is_error is True
    assert "default: deny" in tr.content
