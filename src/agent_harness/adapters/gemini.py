"""Google Gemini adapter (`google-genai` SDK) for the neutral Provider protocol.

Wire shapes verified against ai.google.dev/gemini-api/docs/function-calling
(updated 2026-06-10, fetched 2026-06-14):
- Roles: "user" and "model" (NOT "assistant").
- tools: [{"functionDeclarations":[{name,description,parameters}]}].
- response: candidates[0].content.parts[].functionCall.{name, args}; `args`
  is a DICT/struct, NOT a JSON string.
- tool result: a part {"functionResponse":{name, response:{...}}}, role "user".
- forced: toolConfig.functionCallingConfig.{mode: AUTO|ANY|NONE,
  allowedFunctionNames: [...]}.
- finishReason is STOP even when a functionCall is present -> detect a call by
  the presence of a functionCall part, NEVER by finish reason.

This module lazy-imports `google.genai`; tests/test_boundary.py forbids it in core.
"""

from __future__ import annotations

from typing import Any, Sequence

from ..types import (
    Auto,
    ForcedTool,
    Message,
    ModelResponse,
    Required,
    TextBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)

DEFAULT_MODEL = "gemini-2.5-flash"

# WHY synthesize ids: Gemini function calls have no id field, but the neutral
# ToolUseBlock/ToolResultBlock pair on id. We mint a deterministic id from the
# call's position so repair and result-matching still work.
_ID_PREFIX = "gemini_call_"


def _gemini_tool_config(choice: ToolChoice, tools: Sequence[ToolSpec]) -> dict[str, Any]:
    if isinstance(choice, ForcedTool):
        cfg = {"mode": "ANY", "allowedFunctionNames": [choice.name]}
    elif isinstance(choice, Required):
        cfg = {"mode": "ANY"}
    else:
        cfg = {"mode": "AUTO"}
    return {"functionCallingConfig": cfg}


def messages_to_gemini(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Translate neutral messages to Gemini `contents`."""
    contents: list[dict[str, Any]] = []
    for msg in messages:
        parts: list[dict[str, Any]] = []
        for block in msg.content:
            if isinstance(block, TextBlock):
                parts.append({"text": block.text})
            elif isinstance(block, ToolUseBlock):
                # args is a dict on the wire — no json.dumps (unlike OpenAI).
                parts.append({"functionCall": {"name": block.name, "args": block.input}})
            elif isinstance(block, ToolResultBlock):
                # WHY wrap a string result in {"result": ...}: functionResponse
                # requires a struct response, not a bare scalar.
                parts.append(
                    {
                        "functionResponse": {
                            "name": _name_for_result(messages, block.tool_use_id),
                            "response": {"result": block.content, "is_error": block.is_error},
                        }
                    }
                )
        # WHY map assistant->"model": Gemini's two roles are "user"/"model";
        # tool results go back under "user" (the function-response convention).
        role = "model" if msg.role == "assistant" else "user"
        contents.append({"role": role, "parts": parts})
    return contents


def _name_for_result(messages: Sequence[Message], tool_use_id: str) -> str:
    # functionResponse keys by function NAME, not id; recover the name from the
    # matching prior functionCall so the response binds to the right call.
    for msg in messages:
        for block in msg.content:
            if isinstance(block, ToolUseBlock) and block.id == tool_use_id:
                return block.name
    return "unknown_function"


def tools_to_gemini(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "functionDeclarations": [
                {"name": t.name, "description": t.description, "parameters": t.input_schema}
                for t in tools
            ]
        }
    ]


def parse_gemini_response(payload: dict[str, Any]) -> ModelResponse:
    """Translate a Gemini generate_content response (dict) to ModelResponse."""
    candidates = payload.get("candidates") or []
    if not candidates:
        return ModelResponse(content=[], stop_reason=None)
    candidate = candidates[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    content: list[Any] = []
    call_index = 0
    for part in parts:
        if "text" in part and part["text"]:
            content.append(TextBlock(text=part["text"]))
        elif "functionCall" in part:
            fc = part["functionCall"]
            # Detect a call by PART PRESENCE — finishReason is STOP regardless.
            content.append(
                ToolUseBlock(
                    id=f"{_ID_PREFIX}{call_index}",
                    name=fc["name"],
                    input=dict(fc.get("args") or {}),
                )
            )
            call_index += 1
    usage = payload.get("usageMetadata") or {}
    return ModelResponse(
        content=content,
        stop_reason=candidate.get("finishReason"),
        usage={
            "input_tokens": usage.get("promptTokenCount"),
            "output_tokens": usage.get("candidatesTokenCount"),
        },
    )


class GeminiProvider:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        client: Any | None = None,
        api_key: str | None = None,
    ):
        if client is None:
            # WHY lazy import: keeps google-genai out of the core graph.
            from google import genai  # type: ignore[import-not-found]

            client = genai.Client(api_key=api_key)
        self._client = client
        self._model = model

    def complete(
        self,
        *,
        messages: Sequence[Message],
        system: str | None = None,
        tools: Sequence[ToolSpec] = (),
        tool_choice: ToolChoice = Auto(),
        max_tokens: int = 4096,
    ) -> ModelResponse:
        config: dict[str, Any] = {"max_output_tokens": max_tokens}
        if system is not None:
            config["system_instruction"] = system
        if tools:
            config["tools"] = tools_to_gemini(tools)
            config["tool_config"] = _gemini_tool_config(tool_choice, tools)
        raw = self._client.models.generate_content(
            model=self._model,
            contents=messages_to_gemini(messages),
            config=config,
        )
        # Accept both a real SDK object (.model_dump()) and an injected dict stub.
        payload = raw.model_dump() if hasattr(raw, "model_dump") else raw
        return parse_gemini_response(payload)
