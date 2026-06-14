"""THE proof: the SAME Harness scenario, driven through three different
adapters (Fake / stubbed OpenAI / stubbed Gemini), must yield an IDENTICAL
RunResult — same status, same turn count, same is_error feedback sequence.

Each stub speaks its provider's native wire shape; the harness core sees only
neutral blocks. If the result is identical across adapters, provider-neutrality
is proven by execution, not assertion.

Scenario (4 turns): schema-error -> self-correct -> hook rewrite -> permission
deny -> prose end. Mirrors examples/quickstart.py.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict

from agent_harness import (
    Allow,
    Harness,
    NamePatternRule,
    Rewrite,
    Tool,
    ToolContext,
    ToolResultBlock,
)
from agent_harness.adapters.gemini import GeminiProvider
from agent_harness.adapters.openai_chat import OpenAIProvider
from agent_harness.testing import FakeProvider, text_response, tool_use_response


# --- shared tools/hook/rule (identical across providers) ---------------------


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
    description = "Delete a file."
    input_model = DeleteInput

    def execute(self, parsed: DeleteInput, ctx: ToolContext) -> str:
        raise AssertionError("must never run")


def redact_hook(name, tool_input, ctx):
    if name == "echo" and "secret" in tool_input.get("message", ""):
        return Rewrite({"message": tool_input["message"].replace("secret", "[REDACTED]")})
    return Allow()


def build_harness(provider):
    return Harness(
        provider=provider,
        tools=[EchoTool(), DeleteFileTool()],
        hooks=[redact_hook],
        permission_rules=[NamePatternRule("delete_*", "deny")],
        system="demo",
    )


# --- the four scripted model turns, expressed per provider -------------------
# turn 1: echo with WRONG field (schema error)
# turn 2: echo correctly (with "secret" -> hook rewrites)
# turn 3: delete_file (permission denied)
# turn 4: prose (loop ends)


def fake_provider():
    return FakeProvider(
        [
            tool_use_response("echo", {"msg": "wrong"}, text="echoing"),
            tool_use_response("echo", {"message": "the secret plan"}, text="fixing"),
            tool_use_response("delete_file", {"path": "/etc/passwd"}, text="cleanup"),
            text_response("done"),
        ]
    )


# -- stubbed OpenAI client: scripted, in OpenAI wire shape --------------------


def _openai_turn(name, args_json, text):
    return {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                    "tool_calls": [
                        {"id": f"call_{name}", "type": "function",
                         "function": {"name": name, "arguments": args_json}}
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _openai_prose(text):
    return {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class _ScriptedOpenAICompletions:
    def __init__(self, script):
        self._script = list(script)

    def create(self, **kwargs):
        return self._script.pop(0)


class _ScriptedOpenAIClient:
    def __init__(self, script):
        self.chat = type("C", (), {"completions": _ScriptedOpenAICompletions(script)})()


def openai_provider():
    script = [
        _openai_turn("echo", '{"msg": "wrong"}', "echoing"),
        _openai_turn("echo", '{"message": "the secret plan"}', "fixing"),
        _openai_turn("delete_file", '{"path": "/etc/passwd"}', "cleanup"),
        _openai_prose("done"),
    ]
    return OpenAIProvider("gpt-4o", client=_ScriptedOpenAIClient(script))


# -- stubbed Gemini client: scripted, in Gemini wire shape --------------------


def _gemini_turn(name, args, text):
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [
                    {"text": text},
                    {"functionCall": {"name": name, "args": args}},
                ]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
    }


def _gemini_prose(text):
    return {
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
    }


class _ScriptedGeminiModels:
    def __init__(self, script):
        self._script = list(script)

    def generate_content(self, **kwargs):
        return self._script.pop(0)


class _ScriptedGeminiClient:
    def __init__(self, script):
        self.models = _ScriptedGeminiModels(script)


def gemini_provider():
    script = [
        _gemini_turn("echo", {"msg": "wrong"}, "echoing"),
        _gemini_turn("echo", {"message": "the secret plan"}, "fixing"),
        _gemini_turn("delete_file", {"path": "/etc/passwd"}, "cleanup"),
        _gemini_prose("done"),
    ]
    return GeminiProvider("gemini-2.5-flash", client=_ScriptedGeminiClient(script))


# --- the parametrized proof --------------------------------------------------


def _is_error_flags(result):
    """The ordered sequence of is_error flags across all tool_result blocks."""
    return [
        b.is_error
        for msg in result.messages
        for b in msg.content
        if isinstance(b, ToolResultBlock)
    ]


@pytest.mark.parametrize(
    "make_provider", [fake_provider, openai_provider, gemini_provider],
    ids=["fake", "openai-stub", "gemini-stub"],
)
def test_identical_run_across_providers(make_provider):
    result = build_harness(make_provider()).run("echo then delete")
    assert result.status == "completed"
    assert result.turns == 4
    # schema-error (True), hook-rewritten echo (False), permission-deny (True).
    assert _is_error_flags(result) == [True, False, True]
    # The successful echo result is identical regardless of provider, INCLUDING
    # the hook redaction applied in the neutral pipeline.
    ok_results = [
        b.content
        for msg in result.messages
        for b in msg.content
        if isinstance(b, ToolResultBlock) and not b.is_error
    ]
    assert ok_results == ["echo: the [REDACTED] plan"]


def test_all_three_produce_same_invariant_summary():
    # Cross-check the three results against each other directly.
    results = {
        "fake": build_harness(fake_provider()).run("go"),
        "openai": build_harness(openai_provider()).run("go"),
        "gemini": build_harness(gemini_provider()).run("go"),
    }
    statuses = {k: r.status for k, r in results.items()}
    turns = {k: r.turns for k, r in results.items()}
    flags = {k: _is_error_flags(r) for k, r in results.items()}
    assert set(statuses.values()) == {"completed"}
    assert set(turns.values()) == {4}
    assert list(flags.values())[0] == [True, False, True]
    assert all(f == [True, False, True] for f in flags.values())
