"""Opt-in completion predicate (invariant I-2: a content-only response is not
necessarily task completion).

In a generic tool loop a prose-only turn is a legitimate end. But for many
pipelines "done" means a required tool was called and its output satisfied a
schema — NOT merely "the model stopped calling tools". This module lets a
consumer encode that as a predicate the harness consults before declaring
`completed`; when the predicate says incomplete, the harness injects the reason
and keeps going (bounded by max_turns) — but opt-in, so generic consumers keep
prose-end semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Union

from .tools import ToolContext
from .types import Message


@dataclass(frozen=True)
class Complete:
    """The turn genuinely finished the work."""


@dataclass(frozen=True)
class Incomplete:
    """The turn is NOT done; `reason` is injected so the model self-corrects."""

    reason: str


CompletionVerdict = Union[Complete, Incomplete]

# (messages, ctx) -> verdict. Consulted ONLY on a prose-only (no-tool) turn.
CompletionPredicate = Callable[[Sequence[Message], ToolContext], CompletionVerdict]


def required_tools_called(*tool_names: str) -> CompletionPredicate:
    """A ready-made predicate (I-2): the run isn't complete until every named
    tool has been successfully called at least once in the transcript.

    WHY check the transcript, not the last turn: a required tool may have been
    called several turns earlier; completion is about the whole run's effect.
    """
    from .types import ToolResultBlock, ToolUseBlock

    required = set(tool_names)

    def predicate(messages: Sequence[Message], ctx: ToolContext) -> CompletionVerdict:
        # Map tool_use id -> name, then collect ids whose result was NOT an error.
        id_to_name = {
            b.id: b.name
            for m in messages
            for b in m.content
            if isinstance(b, ToolUseBlock)
        }
        succeeded = {
            id_to_name.get(b.tool_use_id)
            for m in messages
            for b in m.content
            if isinstance(b, ToolResultBlock) and not b.is_error
        }
        missing = required - succeeded
        if missing:
            return Incomplete(
                f"You have not completed the task. Required tool(s) not yet "
                f"successfully called: {', '.join(sorted(missing))}. Call them before finishing."
            )
        return Complete()

    return predicate
