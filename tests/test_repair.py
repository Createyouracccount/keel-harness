"""Pattern 6: invariant repair — no tool_use may go unanswered."""

from __future__ import annotations

from agent_harness import Message, TextBlock, ToolResultBlock, ToolUseBlock
from agent_harness.repair import ORPHAN_RESULT_TEXT, repair_orphan_tool_results


def _assistant_with_tools(*ids):
    return Message(
        role="assistant",
        content=[ToolUseBlock(id=i, name="echo", input={"message": "x"}) for i in ids],
    )


def test_orphan_at_end_gets_synthetic_user_message():
    messages = [
        Message(role="user", content=[TextBlock(text="go")]),
        _assistant_with_tools("tu_1"),
    ]
    repaired = repair_orphan_tool_results(messages)
    assert len(repaired) == 3
    synthetic = repaired[-1]
    assert synthetic.role == "user"
    [tr] = synthetic.content
    assert isinstance(tr, ToolResultBlock)
    assert tr.tool_use_id == "tu_1"
    assert tr.is_error is True
    assert tr.content == ORPHAN_RESULT_TEXT


def test_partially_answered_batch_gets_missing_results_prepended():
    messages = [
        Message(role="user", content=[TextBlock(text="go")]),
        _assistant_with_tools("tu_1", "tu_2"),
        Message(
            role="user",
            content=[ToolResultBlock(tool_use_id="tu_2", content="done", is_error=False)],
        ),
    ]
    repaired = repair_orphan_tool_results(messages)
    user_msg = repaired[2]
    ids = [b.tool_use_id for b in user_msg.content if isinstance(b, ToolResultBlock)]
    assert set(ids) == {"tu_1", "tu_2"}
    # Synthetic results are PREPENDED: the Messages API requires tool_result
    # blocks first, and inserting before existing blocks keeps that property.
    assert user_msg.content[0].tool_use_id == "tu_1"


def test_clean_transcript_is_untouched_and_repair_is_idempotent():
    messages = [
        Message(role="user", content=[TextBlock(text="go")]),
        _assistant_with_tools("tu_1"),
        Message(
            role="user",
            content=[ToolResultBlock(tool_use_id="tu_1", content="ok", is_error=False)],
        ),
        Message(role="assistant", content=[TextBlock(text="done")]),
    ]
    once = repair_orphan_tool_results(messages)
    assert once == messages
    assert repair_orphan_tool_results(once) == once
