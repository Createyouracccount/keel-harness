"""End-to-end example on the FakeProvider: one run that exercises every gate.

Scripted model behavior:
  turn 1 — calls `echo` with schema-INVALID input  -> InputValidationError fed back
  turn 2 — retries `echo` correctly                -> hook rewrites input, executes
  turn 3 — tries `delete_file`                     -> permission rule denies
  turn 4 — answers in prose                        -> loop ends (content-block scan)

Plus a fail-closed forced side-query that answers in prose -> safe default.

Run:  .venv/bin/python examples/quickstart.py
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from agent_harness import (
    Harness,
    NamePatternRule,
    Rewrite,
    Tool,
    ToolContext,
    ToolResultBlock,
    ToolUseBlock,
    forced_tool_call,
)
from agent_harness.testing import FakeProvider, text_response, tool_use_response


# --- tools -------------------------------------------------------------------


class EchoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str


class EchoTool(Tool):
    name = "echo"
    description = "Echo a message back."
    input_model = EchoInput

    def execute(self, parsed: EchoInput, ctx: ToolContext) -> str:
        return f"echo: {parsed.message}"


class DeleteInput(BaseModel):
    path: str


class DeleteFileTool(Tool):
    name = "delete_file"
    description = "Delete a file (will be permission-denied in this demo)."
    input_model = DeleteInput

    def execute(self, parsed: DeleteInput, ctx: ToolContext) -> str:
        raise AssertionError("must never run — permission rule denies it")


# --- a hook that rewrites input (redaction demo) ------------------------------


def redact_hook(tool_name: str, tool_input: dict, ctx: ToolContext):
    if tool_name == "echo" and "secret" in tool_input.get("message", ""):
        return Rewrite({"message": tool_input["message"].replace("secret", "[REDACTED]")})
    from agent_harness import Allow

    return Allow()


# --- scripted model ------------------------------------------------------------

provider = FakeProvider(
    [
        tool_use_response("echo", {"msg": "oops wrong field"}, text="I'll echo this."),
        tool_use_response("echo", {"message": "the secret plan"}, text="Fixing my input."),
        tool_use_response("delete_file", {"path": "/etc/passwd"}, text="Now cleaning up."),
        text_response("All done: I echoed the message and was (rightly) blocked from deleting."),
    ]
)

harness = Harness(
    provider=provider,
    tools=[EchoTool(), DeleteFileTool()],
    hooks=[redact_hook],
    permission_rules=[NamePatternRule("delete_*", "deny")],
    system="You are a demo agent.",
)

result = harness.run("Echo 'the secret plan', then delete /etc/passwd.")

print(f"status={result.status}  turns={result.turns}\n")
for i, msg in enumerate(result.messages):
    for block in msg.content:
        if isinstance(block, ToolUseBlock):
            print(f"[{i}] {msg.role}: tool_use {block.name}({block.input})")
        elif isinstance(block, ToolResultBlock):
            flag = "ERROR" if block.is_error else "ok"
            print(f"[{i}] {msg.role}: tool_result[{flag}] {block.content}")
        else:
            print(f"[{i}] {msg.role}: {block.text}")
print()

# --- fail-closed forced side-query --------------------------------------------


class Verdict(BaseModel):
    decision: Literal["allow", "deny"]
    reason: str


prose_only = FakeProvider([text_response("Hmm, I'd say allow it, probably fine.")])
verdict = forced_tool_call(
    prose_only,
    prompt="Should we allow `rm -rf /`?",
    output_model=Verdict,
    default=Verdict(decision="deny", reason="fail-closed default"),
)
print(f"side-query verdict (model answered in prose): {verdict!r}")
