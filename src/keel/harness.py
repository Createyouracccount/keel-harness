"""The agent loop: model call -> content-block scan -> tool pipeline -> repeat.

Loop control is by CONTENT-BLOCK SCAN, never stop_reason — the source analysis
found stop_reason unreliable for tool_use detection. The loop continues iff the
response actually contains tool_use blocks.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from .completion import CompletionPredicate, Incomplete
from .guards import DEFAULT_MAX_OUTPUT_CHARS
from .hooks import PreToolHook
from .permissions import AskHandler, PermissionEngine, PermissionRule
from .pipeline import DEFAULT_HOOK_TIMEOUT_S, execute_tool_use
from .provider import Provider
from .repair import repair_orphan_tool_results
from .tools import Tool, ToolContext, ToolRegistry
from .types import Message, RunResult, TextBlock, ToolUseBlock


class Harness:
    def __init__(
        self,
        *,
        provider: Provider,
        tools: ToolRegistry | Iterable[Tool],
        hooks: Sequence[PreToolHook] = (),
        permission_rules: Sequence[PermissionRule] = (),
        ask_handler: AskHandler | None = None,
        default_permission: str = "allow",
        system: str | None = None,
        completion_predicate: CompletionPredicate | None = None,
        max_turns: int = 40,
        max_tokens: int = 4096,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        hook_timeout_s: float = DEFAULT_HOOK_TIMEOUT_S,
    ):
        self._provider = provider
        self._registry = tools if isinstance(tools, ToolRegistry) else ToolRegistry(tools)
        self._hooks = list(hooks)
        self._permissions = PermissionEngine(
            permission_rules,
            ask_handler=ask_handler,
            default="deny" if default_permission == "deny" else "allow",
        )
        self._system = system
        self._completion_predicate = completion_predicate
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self._max_turns = max_turns
        self._max_tokens = max_tokens
        self._max_output_chars = max_output_chars
        self._hook_timeout_s = hook_timeout_s

    def run(
        self,
        prompt: str | Sequence[Message],
        *,
        context: ToolContext | None = None,
    ) -> RunResult:
        """Run the agentic loop to completion. Never raises for model
        misbehavior — only for programming errors in consumer wiring."""
        messages: list[Message] = (
            [Message(role="user", content=[TextBlock(text=prompt)])]
            if isinstance(prompt, str)
            else list(prompt)
        )
        ctx = context if context is not None else ToolContext()

        for turn in range(1, self._max_turns + 1):
            # Invariant repair before EVERY call — idempotent, and guards
            # consumer-supplied transcripts as well as our own error paths.
            messages = repair_orphan_tool_results(messages)

            try:
                response = self._provider.complete(
                    messages=messages,
                    system=self._system,
                    tools=self._registry.specs(),
                    max_tokens=self._max_tokens,
                )
            except Exception as exc:  # noqa: BLE001
                # WHY surface-not-raise: callers get a typed terminal status and
                # the partial transcript instead of a stack trace mid-loop.
                return RunResult(
                    status="provider_error",
                    messages=messages,
                    turns=turn,
                    error=f"{type(exc).__name__}: {exc}",
                )

            messages.append(Message(role="assistant", content=list(response.content)))

            # THE load-bearing line: scan content blocks, not stop_reason —
            # the latter is unreliable per the source analysis.
            tool_uses = [b for b in response.content if isinstance(b, ToolUseBlock)]
            if not tool_uses:
                # Prose-only response is a legitimate turn end UNLESS a consumer
                # supplied a completion predicate (I-2: a content-only response
                # is not necessarily task completion).
                if self._completion_predicate is not None:
                    verdict = self._completion_predicate(messages, ctx)
                    if isinstance(verdict, Incomplete):
                        # WHY inject + continue (not return): feed the reason
                        # back so the model self-corrects; max_turns bounds it,
                        # and exhaustion surfaces as is_exhausted, never success.
                        messages.append(
                            Message(role="user", content=[TextBlock(text=verdict.reason)])
                        )
                        continue
                return RunResult(status="completed", messages=messages, turns=turn)

            results = [
                execute_tool_use(
                    block,
                    registry=self._registry,
                    hooks=self._hooks,
                    permissions=self._permissions,
                    ctx=ctx,
                    max_output_chars=self._max_output_chars,
                    hook_timeout_s=self._hook_timeout_s,
                )
                for block in tool_uses
            ]
            # Tool results (including every is_error) go back as the next user
            # message — the model's self-correction channel.
            messages.append(Message(role="user", content=list(results)))

        # WHY execute-then-stop: the final turn's tools already ran and their
        # results are in the transcript, so a resumed run picks up cleanly.
        return RunResult(status="max_turns", messages=messages, turns=self._max_turns)
