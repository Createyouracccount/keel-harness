"""OpenAI Chat Completions adapter for the neutral Provider protocol.

Wire shapes verified against developers.openai.com function-calling docs
(fetched 2026-06-14):
- tools[]: {"type":"function","function":{name,description,parameters}}
- forced tool (Chat Completions, NESTED): {"type":"function","function":{"name":...}};
  string choices "auto" | "required" | "none".
- response: choices[0].message.tool_calls[] with function.arguments as a
  JSON STRING (must json.loads; may be malformed).
- finish_reason "tool_calls" when a tool is called.
- tool result: {"role":"tool","tool_call_id":...,"content":...}, and the
  assistant message bearing tool_calls must be replayed BEFORE the tool msgs.

This module lazy-imports `openai`; tests/test_boundary.py forbids it in core.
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
    TextBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)

DEFAULT_MODEL = "gpt-4o"


def _openai_tool_choice(choice: ToolChoice) -> Any:
    # WHY nested function form: Chat Completions spells a named force as
    # {"type":"function","function":{"name":...}} (the flat form is Responses-API).
    if isinstance(choice, ForcedTool):
        return {"type": "function", "function": {"name": choice.name}}
    if isinstance(choice, Required):
        return "required"
    return "auto"


def messages_to_openai(messages: Sequence[Message], system: str | None) -> list[dict[str, Any]]:
    """Translate neutral messages to OpenAI's flat message list."""
    out: list[dict[str, Any]] = []
    if system is not None:
        # WHY a system message (not a separate param): Chat Completions carries
        # system instructions as the first message in the same array.
        out.append({"role": "system", "content": system})
    for msg in messages:
        tool_results = [b for b in msg.content if isinstance(b, ToolResultBlock)]
        tool_uses = [b for b in msg.content if isinstance(b, ToolUseBlock)]
        texts = [b for b in msg.content if isinstance(b, TextBlock)]

        if msg.role == "user" and tool_results:
            # WHY one OpenAI "tool" message PER result: OpenAI keys each result
            # by tool_call_id in its own message, unlike Anthropic's batching.
            for tr in tool_results:
                out.append(
                    {"role": "tool", "tool_call_id": tr.tool_use_id, "content": tr.content}
                )
            # Any accompanying user text rides in a following user message.
            if texts:
                out.append({"role": "user", "content": "".join(t.text for t in texts)})
            continue

        if msg.role == "assistant" and tool_uses:
            # WHY arguments serialized back to a STRING: OpenAI requires the
            # replayed assistant tool_calls to mirror its own JSON-string form.
            out.append(
                {
                    "role": "assistant",
                    "content": "".join(t.text for t in texts) or None,
                    "tool_calls": [
                        {
                            "id": tu.id,
                            "type": "function",
                            "function": {"name": tu.name, "arguments": json.dumps(tu.input)},
                        }
                        for tu in tool_uses
                    ],
                }
            )
            continue

        out.append({"role": msg.role, "content": "".join(t.text for t in texts)})
    return out


def tools_to_openai(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.input_schema},
        }
        for t in tools
    ]


def parse_openai_response(payload: dict[str, Any]) -> ModelResponse:
    """Translate an OpenAI completion (dict) back to neutral ModelResponse."""
    choice = payload["choices"][0]
    message = choice["message"]
    content: list[Any] = []
    if message.get("content"):
        content.append(TextBlock(text=message["content"]))
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            # WHY pass {} (not raise): malformed arguments are model error, and
            # the empty dict flows through the schema gate to an is_error result.
            args = {}
        content.append(ToolUseBlock(id=call["id"], name=fn["name"], input=args))
    usage = payload.get("usage") or {}
    return ModelResponse(
        content=content,
        stop_reason=choice.get("finish_reason"),
        usage={
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
        },
    )


class OpenAIProvider:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        client: Any | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        if client is None:
            # WHY lazy import: keeps the `openai` SDK out of the core graph.
            from openai import OpenAI  # type: ignore[import-not-found]

            client = OpenAI(api_key=api_key, base_url=base_url)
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
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages_to_openai(messages, system),
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools_to_openai(tools)
            kwargs["tool_choice"] = _openai_tool_choice(tool_choice)
        completion = self._client.chat.completions.create(**kwargs)
        # WHY accept both: the real SDK returns a pydantic object (.model_dump());
        # injected stubs hand back a plain dict. Normalize to dict either way.
        payload = completion.model_dump() if hasattr(completion, "model_dump") else completion
        return parse_openai_response(payload)
