"""AWS Bedrock adapter for Anthropic Claude via the Messages API (InvokeModel).

Request/response shapes verified against the AWS Bedrock Anthropic Messages
docs and Anthropic's Bedrock page, fetched 2026-06-12:
- anthropic_version must be exactly "bedrock-2023-05-31"; the model goes in
  the invoke_model modelId parameter, not the body.
- tool_choice {"type": "tool", "name": ...} is supported on Bedrock.
- boto3 service name: "bedrock-runtime"; response body is a StreamingBody.

This is the ONLY module allowed to import boto3 (lazily), keeping the core
provider-agnostic — tests/test_boundary.py enforces this mechanically.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from ..types import (
    Auto,
    ForcedTool,
    Message,
    ModelResponse,
    Required,
    ToolChoice,
    ToolSpec,
    message_to_wire,
    wire_to_block,
)

# Anthropic's Bedrock docs recommend the global inference-profile prefix.
DEFAULT_MODEL_ID = "global.anthropic.claude-sonnet-4-6"
BEDROCK_ANTHROPIC_VERSION = "bedrock-2023-05-31"


def _anthropic_tool_choice(choice: ToolChoice) -> dict[str, Any]:
    # WHY translate intent here: Anthropic spells the three intents as
    # {"type":"auto"|"any"|"tool"}; ForcedTool also carries the name.
    if isinstance(choice, ForcedTool):
        return {"type": "tool", "name": choice.name}
    if isinstance(choice, Required):
        return {"type": "any"}
    return {"type": "auto"}


class BedrockClaudeProvider:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        client: Any | None = None,
        region_name: str | None = None,
    ):
        if client is None:
            # WHY lazy import: keeps boto3 out of the core dependency graph;
            # only consumers who actually construct this adapter pay for it.
            import boto3  # type: ignore[import-untyped]

            client = boto3.client("bedrock-runtime", region_name=region_name)
        self._client = client
        self._model_id = model_id

    def complete(
        self,
        *,
        messages: Sequence[Message],
        system: str | None = None,
        tools: Sequence[ToolSpec] = (),
        tool_choice: ToolChoice = Auto(),
        max_tokens: int = 4096,
    ) -> ModelResponse:
        body: dict[str, Any] = {
            "anthropic_version": BEDROCK_ANTHROPIC_VERSION,
            "max_tokens": max_tokens,
            "messages": [message_to_wire(m) for m in messages],
        }
        if system is not None:
            body["system"] = system
        if tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in tools
            ]
            # WHY only send tool_choice when tools exist: providers reject a
            # tool_choice with no tools declared.
            body["tool_choice"] = _anthropic_tool_choice(tool_choice)

        raw = self._client.invoke_model(
            modelId=self._model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        payload = json.loads(raw["body"].read())
        return ModelResponse(
            content=[wire_to_block(b) for b in payload.get("content", [])],
            stop_reason=payload.get("stop_reason"),
            usage=payload.get("usage", {}),
        )
