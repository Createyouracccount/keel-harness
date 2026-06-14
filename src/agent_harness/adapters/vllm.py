"""vLLM adapter — vLLM serves an OpenAI-compatible /v1/chat/completions
endpoint, so this is the OpenAIProvider pointed at a local base_url.

Verified against docs.vllm.ai tool_calling (fetched 2026-06-14):
- Drop-in via OpenAI SDK: OpenAI(base_url="http://host:8000/v1", api_key="EMPTY").
- Response shape is OpenAI-identical (tool_calls, arguments as JSON string,
  finish_reason "tool_calls").

DEGRADATION NOTES (why this is a thin subclass, not a copy):
- Tool calling requires the server launched with --enable-auto-tool-choice and
  a matching --tool-call-parser; otherwise tool_calls never appear and the
  harness simply sees prose (loop ends cleanly — no crash).
- tool_choice "auto" needs --enable-auto-tool-choice; "required" and named
  forcing use guided decoding and may NOT be supported by every parser/model
  (e.g. pythonic parsers can't mix text+calls; some models lack parallel calls).
  When a backend ignores forcing, forced_tool_call() still fails closed: a
  non-forced or prose answer yields no valid tool block -> safe default.
- Parser availability is version-dependent; pin to your deployed vLLM version.

This module imports nothing new — it reuses the openai SDK via OpenAIProvider,
so test_boundary.py's openai rule already covers it.
"""

from __future__ import annotations

from typing import Any

from .openai_chat import OpenAIProvider


class VLLMOpenAIProvider(OpenAIProvider):
    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        client: Any | None = None,
    ):
        # WHY require an explicit model: vLLM serves whatever checkpoint was
        # loaded; there is no sensible default model id like OpenAI's gpt-4o.
        super().__init__(model, client=client, api_key=api_key, base_url=base_url)
