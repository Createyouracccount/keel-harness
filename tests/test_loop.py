"""Pattern 1 (content-block loop control) + pattern 7 (max-turns guard)."""

from __future__ import annotations

from agent_harness import Harness, ToolResultBlock
from agent_harness.testing import ExplodingProvider, FakeProvider, text_response, tool_use_response


def test_litmus_a_prose_only_ends_cleanly(echo_tool):
    """LITMUS (a): model returns prose with no tool call -> loop ends, no crash."""
    provider = FakeProvider([text_response("Just an answer, no tools needed.")])
    result = Harness(provider=provider, tools=[echo_tool]).run("hi")
    assert result.status == "completed"
    assert result.turns == 1
    assert result.last_text == "Just an answer, no tools needed."
    assert echo_tool.executions == []


def test_tool_use_continues_loop_and_feeds_result_back(echo_tool):
    provider = FakeProvider(
        [
            tool_use_response("echo", {"message": "hi"}, text="Let me echo that."),
            text_response("Done."),
        ]
    )
    result = Harness(provider=provider, tools=[echo_tool]).run("say hi")
    assert result.status == "completed"
    assert result.turns == 2
    assert echo_tool.executions == ["hi"]
    # The second model call must have seen the tool_result in the transcript.
    second_call = provider.calls[1]
    last_msg = second_call.messages[-1]
    assert last_msg.role == "user"
    [tr] = [b for b in last_msg.content if isinstance(b, ToolResultBlock)]
    assert tr.content == "echo: hi"
    assert tr.is_error is False


def test_loop_ignores_stop_reason_entirely(echo_tool):
    """A response whose stop_reason LIES (says end_turn) but contains a
    tool_use block must still continue the loop — content scan wins."""
    provider = FakeProvider(
        [
            tool_use_response("echo", {"message": "x"}, stop_reason="end_turn"),
            text_response("ok"),
        ]
    )
    result = Harness(provider=provider, tools=[echo_tool]).run("go")
    assert result.status == "completed"
    assert result.turns == 2
    assert echo_tool.executions == ["x"]


def test_max_turns_ceiling(echo_tool):
    # A model that never stops calling tools must hit the ceiling, with the
    # final batch's results still appended (clean resume point).
    responses = [tool_use_response("echo", {"message": str(i)}) for i in range(10)]
    provider = FakeProvider(responses)
    result = Harness(provider=provider, tools=[echo_tool], max_turns=3).run("loop forever")
    assert result.status == "max_turns"
    assert result.turns == 3
    assert len(provider.calls) == 3
    assert result.messages[-1].role == "user"  # final tool_results present


def test_provider_error_is_surfaced_not_raised(echo_tool):
    result = Harness(provider=ExplodingProvider(), tools=[echo_tool]).run("hi")
    assert result.status == "provider_error"
    assert "simulated outage" in (result.error or "")
