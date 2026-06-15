"""Permission rules with deny > ask > allow precedence.

Rules are consulted for every tool call after hooks. 'ask' defers to a
consumer-supplied handler; with no handler configured, ask resolves to deny
(fail-closed) — an unattended agent must not self-approve.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal, Optional, Protocol

PermissionBehavior = Literal["allow", "deny", "ask"]

# (tool_name, tool_input) -> approved?
AskHandler = Callable[[str, dict[str, Any]], bool]


class PermissionRule(Protocol):
    def evaluate(
        self, tool_name: str, tool_input: dict[str, Any]
    ) -> Optional[PermissionBehavior]:
        """Return a behavior if this rule matches the call, else None."""
        ...


@dataclass(frozen=True)
class NamePatternRule:
    """Convenience rule: glob-match on the tool name (e.g. 'mcp__*', 'delete_*')."""

    pattern: str
    behavior: PermissionBehavior

    def evaluate(
        self, tool_name: str, tool_input: dict[str, Any]
    ) -> Optional[PermissionBehavior]:
        return self.behavior if fnmatch.fnmatchcase(tool_name, self.pattern) else None


@dataclass(frozen=True)
class PermissionDecision:
    behavior: Literal["allow", "deny"]
    reason: str | None = None


class PermissionEngine:
    def __init__(
        self,
        rules: Iterable[PermissionRule] = (),
        *,
        ask_handler: AskHandler | None = None,
        default: Literal["allow", "deny"] = "allow",
    ):
        self._rules = list(rules)
        self._ask_handler = ask_handler
        self._default = default

    def decide(self, tool_name: str, tool_input: dict[str, Any]) -> PermissionDecision:
        # WHY collect-then-rank instead of first-match-wins: precedence is
        # deny > ask > allow regardless of rule registration order, so a
        # consumer can't accidentally shadow a deny rule with an earlier allow.
        behaviors = {
            b for rule in self._rules if (b := rule.evaluate(tool_name, tool_input))
        }
        if "deny" in behaviors:
            return PermissionDecision("deny", f"denied by permission rule for '{tool_name}'")
        if "ask" in behaviors:
            if self._ask_handler is None:
                # WHY fail-closed: 'ask' with nobody to ask must not become 'allow'.
                return PermissionDecision(
                    "deny",
                    f"'{tool_name}' requires approval and no approval handler is configured",
                )
            if self._ask_handler(tool_name, tool_input):
                return PermissionDecision("allow")
            return PermissionDecision("deny", f"approval for '{tool_name}' was refused")
        if "allow" in behaviors:
            return PermissionDecision("allow")
        if self._default == "allow":
            return PermissionDecision("allow")
        return PermissionDecision("deny", f"no rule matched '{tool_name}' (default: deny)")
