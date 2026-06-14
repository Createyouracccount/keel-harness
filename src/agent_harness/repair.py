"""Invariant repair: every tool_use block must be answered by a tool_result
in the immediately following user message, or the provider rejects the
transcript. Crashes and aborts can orphan tool_use blocks; this module
synthesizes the missing results instead of letting the next API call 400.
"""

from __future__ import annotations

from .types import Message, ToolResultBlock, ToolUseBlock

ORPHAN_RESULT_TEXT = "Tool execution was interrupted before producing a result."


def repair_orphan_tool_results(messages: list[Message]) -> list[Message]:
    """Return a transcript where every tool_use has a matching tool_result.

    WHY run before every provider call (not just on error paths): the repair
    is idempotent and cheap, and a guard that only runs on the paths you
    remembered to instrument is not an invariant.
    """
    repaired: list[Message] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        repaired.append(msg)
        tool_use_ids = [
            b.id for b in msg.content if isinstance(b, ToolUseBlock)
        ] if msg.role == "assistant" else []
        if not tool_use_ids:
            i += 1
            continue

        nxt = messages[i + 1] if i + 1 < len(messages) else None
        if nxt is not None and nxt.role == "user":
            answered = {
                b.tool_use_id for b in nxt.content if isinstance(b, ToolResultBlock)
            }
            missing = [tid for tid in tool_use_ids if tid not in answered]
            if missing:
                synthetic = [
                    ToolResultBlock(tool_use_id=tid, content=ORPHAN_RESULT_TEXT, is_error=True)
                    for tid in missing
                ]
                # WHY prepend: the Messages API requires tool_result blocks to
                # come first in the user message's content.
                repaired.append(Message(role="user", content=synthetic + list(nxt.content)))
            else:
                repaired.append(nxt)
            i += 2
            continue

        # No following user message at all — synthesize one.
        repaired.append(
            Message(
                role="user",
                content=[
                    ToolResultBlock(tool_use_id=tid, content=ORPHAN_RESULT_TEXT, is_error=True)
                    for tid in tool_use_ids
                ],
            )
        )
        i += 1
    return repaired
