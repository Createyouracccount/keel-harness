"""Thin adapter test with an injected stub client — no boto3, no network.
Verifies the wire shapes confirmed against AWS docs (fetched 2026-06-12)."""

from __future__ import annotations

import json

from agent_harness import ForcedTool, Message, TextBlock, ToolSpec, ToolUseBlock
from agent_harness.adapters.bedrock import BEDROCK_ANTHROPIC_VERSION, BedrockClaudeProvider


class _StubBody:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._raw


class _StubClient:
    def __init__(self, payload: dict):
        self._payload = payload
        self.requests: list[dict] = []

    def invoke_model(self, **kwargs):
        self.requests.append(kwargs)
        return {"body": _StubBody(self._payload)}


def test_request_and_response_round_trip():
    client = _StubClient(
        {
            "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "toolu_1", "name": "echo", "input": {"message": "hi"}},
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    )
    provider = BedrockClaudeProvider("global.anthropic.claude-sonnet-4-6", client=client)

    response = provider.complete(
        messages=[Message(role="user", content=[TextBlock(text="say hi")])],
        system="be terse",
        tools=[ToolSpec(name="echo", description="Echo.", input_schema={"type": "object"})],
        tool_choice=ForcedTool("echo"),
        max_tokens=256,
    )

    # Request shape (per AWS Bedrock Anthropic Messages docs).
    req = client.requests[0]
    assert req["modelId"] == "global.anthropic.claude-sonnet-4-6"
    assert req["contentType"] == "application/json"
    body = json.loads(req["body"])
    assert body["anthropic_version"] == BEDROCK_ANTHROPIC_VERSION
    assert body["max_tokens"] == 256
    assert body["system"] == "be terse"
    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "say hi"}]}
    ]
    assert body["tools"] == [
        {"name": "echo", "description": "Echo.", "input_schema": {"type": "object"}}
    ]
    assert body["tool_choice"] == {"type": "tool", "name": "echo"}

    # Response parsing.
    assert response.stop_reason == "tool_use"
    assert response.usage["output_tokens"] == 5
    [text, tool_use] = response.content
    assert isinstance(text, TextBlock) and text.text == "Checking."
    assert isinstance(tool_use, ToolUseBlock)
    assert tool_use.name == "echo" and tool_use.input == {"message": "hi"}
