"""Pattern 2: error-as-tool-result — unknown tools and execution crashes
become is_error results, never raised exceptions."""

from __future__ import annotations

from agent_harness import Harness, ToolResultBlock
from agent_harness.testing import FakeProvider, text_response, tool_use_response

from conftest import FailingTool


def _tool_results(result, index=2):
    msg = result.messages[index]
    return [b for b in msg.content if isinstance(b, ToolResultBlock)]


def test_litmus_b_hallucinated_tool_name(echo_tool):
    """LITMUS (b): unknown tool -> is_error result, loop continues, no raise."""
    provider = FakeProvider(
        [
            tool_use_response("definitely_not_a_tool", {"x": 1}),
            text_response("I see, let me reconsider."),
        ]
    )
    result = Harness(provider=provider, tools=[echo_tool]).run("go")
    assert result.status == "completed"
    [tr] = _tool_results(result)
    assert tr.is_error is True
    assert "No such tool available: definitely_not_a_tool" in tr.content
    assert "echo" in tr.content  # corrective hint lists what IS available
    assert len(provider.calls) == 2  # the loop continued and fed the error back


def test_execution_exception_becomes_is_error(echo_tool):
    provider = FakeProvider(
        [
            tool_use_response("explode", {"message": "x"}),
            text_response("noted"),
        ]
    )
    result = Harness(provider=provider, tools=[echo_tool, FailingTool()]).run("go")
    assert result.status == "completed"
    [tr] = _tool_results(result)
    assert tr.is_error is True
    assert "failed during execution" in tr.content
    assert "boom" in tr.content
