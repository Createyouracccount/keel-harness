"""Gemini adapter wire-translation tests (zero network, injected stub).
Stub modeled on ai.google.dev/gemini-api function-calling shapes (2026-06-14)."""

from __future__ import annotations

from agent_harness import (
    ForcedTool,
    Message,
    Required,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from agent_harness.adapters.gemini import GeminiProvider


class _Models:
    def __init__(self, payload):
        self.payload = payload
        self.kwargs = None

    def generate_content(self, **kwargs):
        self.kwargs = kwargs
        return self.payload


class _StubGeminiClient:
    def __init__(self, payload):
        self.models = _Models(payload)


# finishReason is STOP even though a functionCall is present.
_FUNCTION_CALL_RESPONSE = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [
                    {"text": "Checking."},
                    {"functionCall": {"name": "echo", "args": {"message": "hi"}}},
                ],
            },
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {"promptTokenCount": 27, "candidatesTokenCount": 9, "totalTokenCount": 36},
}


def test_request_roles_tools_and_forced_config():
    client = _StubGeminiClient(_FUNCTION_CALL_RESPONSE)
    GeminiProvider("gemini-2.5-flash", client=client).complete(
        messages=[
            Message(role="user", content=[TextBlock(text="say hi")]),
            Message(role="assistant", content=[TextBlock(text="ok")]),
        ],
        system="be terse",
        tools=[ToolSpec("echo", "Echo.", {"type": "object"})],
        tool_choice=ForcedTool("echo"),
        max_tokens=128,
    )
    kw = client.models.kwargs
    assert kw["model"] == "gemini-2.5-flash"
    # assistant -> "model"; user stays "user".
    assert [c["role"] for c in kw["contents"]] == ["user", "model"]
    assert kw["config"]["system_instruction"] == "be terse"
    assert kw["config"]["tools"][0]["functionDeclarations"][0]["name"] == "echo"
    # ForcedTool -> ANY mode with the allowed-name list.
    fcc = kw["config"]["tool_config"]["functionCallingConfig"]
    assert fcc == {"mode": "ANY", "allowedFunctionNames": ["echo"]}


def test_required_maps_to_any_without_name():
    client = _StubGeminiClient(_FUNCTION_CALL_RESPONSE)
    GeminiProvider("gemini-2.5-flash", client=client).complete(
        messages=[Message(role="user", content=[TextBlock(text="x")])],
        tools=[ToolSpec("echo", "Echo.", {"type": "object"})],
        tool_choice=Required(),
    )
    fcc = client.models.kwargs["config"]["tool_config"]["functionCallingConfig"]
    assert fcc == {"mode": "ANY"}


def test_response_parsing_detects_call_by_part_not_finish_reason():
    provider = GeminiProvider("gemini-2.5-flash", client=_StubGeminiClient(_FUNCTION_CALL_RESPONSE))
    resp = provider.complete(messages=[Message(role="user", content=[TextBlock(text="hi")])])
    assert resp.stop_reason == "STOP"  # carried, never used for detection
    assert resp.usage == {"input_tokens": 27, "output_tokens": 9}
    [text, tool_use] = resp.content
    assert isinstance(text, TextBlock) and text.text == "Checking."
    assert isinstance(tool_use, ToolUseBlock)
    assert tool_use.name == "echo"
    # args is already a dict on the wire — no JSON-string parse.
    assert tool_use.input == {"message": "hi"}


def test_tool_result_serializes_to_function_response():
    client = _StubGeminiClient(_FUNCTION_CALL_RESPONSE)
    GeminiProvider("gemini-2.5-flash", client=client).complete(
        messages=[
            Message(role="assistant", content=[ToolUseBlock(id="gemini_call_0", name="echo", input={"message": "hi"})]),
            Message(role="user", content=[ToolResultBlock(tool_use_id="gemini_call_0", content="echo: hi")]),
        ]
    )
    contents = client.models.kwargs["contents"]
    fr_part = contents[1]["parts"][0]["functionResponse"]
    # functionResponse keys by NAME (recovered from the matching call), not id.
    assert fr_part["name"] == "echo"
    assert fr_part["response"]["result"] == "echo: hi"
