"""Pattern 3: schema gate — invalid input never reaches execute()."""

from __future__ import annotations

from agent_harness import Harness, ToolContext, ToolResultBlock
from agent_harness.testing import FakeProvider, text_response, tool_use_response


def _first_tool_result(result):
    [tr] = [b for b in result.messages[2].content if isinstance(b, ToolResultBlock)]
    return tr


def test_litmus_c_schema_invalid_input_no_execution(echo_tool):
    """LITMUS (c): schema-invalid input -> corrective is_error, NO execution."""
    provider = FakeProvider(
        [
            tool_use_response("echo", {"wrong_field": 123}),
            text_response("retrying"),
        ]
    )
    result = Harness(provider=provider, tools=[echo_tool]).run("go")
    tr = _first_tool_result(result)
    assert tr.is_error is True
    assert "InputValidationError" in tr.content
    assert "message" in tr.content  # names the missing field
    assert "retry" in tr.content  # corrective hint
    assert echo_tool.executions == []  # the gate held: nothing executed


def test_semantic_validation_blocks_then_allows(write_tool):
    provider = FakeProvider(
        [
            tool_use_response("write_file", {"path": "/tmp/a.txt", "content": "hi"}),
            text_response("ok"),
        ]
    )
    result = Harness(provider=provider, tools=[write_tool]).run("write it")
    tr = _first_tool_result(result)
    assert tr.is_error is True
    assert "has not been read yet" in tr.content
    assert write_tool.writes == []

    # Same call with the precondition satisfied executes.
    ctx = ToolContext(state={"read_files": {"/tmp/a.txt"}})
    provider2 = FakeProvider(
        [
            tool_use_response("write_file", {"path": "/tmp/a.txt", "content": "hi"}),
            text_response("ok"),
        ]
    )
    result2 = Harness(provider=provider2, tools=[write_tool]).run("write it", context=ctx)
    tr2 = _first_tool_result(result2)
    assert tr2.is_error is False
    assert write_tool.writes == [("/tmp/a.txt", "hi")]
