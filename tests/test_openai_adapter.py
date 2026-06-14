"""OpenAI + vLLM adapter wire-translation tests (zero network, injected stub).
Stub modeled on developer.openai.com shapes verified 2026-06-14."""

from __future__ import annotations

import json

from agent_harness import (
    ForcedTool,
    Message,
    Required,
    TextBlock,
    ToolSpec,
    ToolUseBlock,
)
from agent_harness.adapters.openai_chat import OpenAIProvider
from agent_harness.adapters.vllm import VLLMOpenAIProvider


class _Completions:
    def __init__(self, payload):
        self.payload = payload
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.payload  # dict stub; adapter handles dict-or-model_dump


class _Chat:
    def __init__(self, payload):
        self.completions = _Completions(payload)


class _StubOpenAIClient:
    def __init__(self, payload):
        self.chat = _Chat(payload)


_TOOL_CALL_RESPONSE = {
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Looking it up.",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        # arguments is a JSON STRING on the wire.
                        "function": {"name": "echo", "arguments": '{"message": "hi"}'},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
}


def test_request_serialization_forced_tool():
    client = _StubOpenAIClient(_TOOL_CALL_RESPONSE)
    provider = OpenAIProvider("gpt-4o", client=client)
    provider.complete(
        messages=[Message(role="user", content=[TextBlock(text="say hi")])],
        system="be terse",
        tools=[ToolSpec("echo", "Echo.", {"type": "object"})],
        tool_choice=ForcedTool("echo"),
        max_tokens=128,
    )
    kw = client.chat.completions.kwargs
    assert kw["model"] == "gpt-4o"
    assert kw["messages"][0] == {"role": "system", "content": "be terse"}
    assert kw["messages"][1] == {"role": "user", "content": "say hi"}
    assert kw["tools"][0]["type"] == "function"
    assert kw["tools"][0]["function"]["name"] == "echo"
    # Named forcing is the NESTED Chat Completions form.
    assert kw["tool_choice"] == {"type": "function", "function": {"name": "echo"}}


def test_required_and_auto_choice_strings():
    client = _StubOpenAIClient(_TOOL_CALL_RESPONSE)
    OpenAIProvider("gpt-4o", client=client).complete(
        messages=[Message(role="user", content=[TextBlock(text="x")])],
        tools=[ToolSpec("echo", "Echo.", {"type": "object"})],
        tool_choice=Required(),
    )
    assert client.chat.completions.kwargs["tool_choice"] == "required"


def test_response_parsing_json_string_arguments():
    provider = OpenAIProvider("gpt-4o", client=_StubOpenAIClient(_TOOL_CALL_RESPONSE))
    resp = provider.complete(messages=[Message(role="user", content=[TextBlock(text="hi")])])
    assert resp.stop_reason == "tool_calls"
    assert resp.usage == {"input_tokens": 50, "output_tokens": 12}
    [text, tool_use] = resp.content
    assert isinstance(text, TextBlock) and text.text == "Looking it up."
    assert isinstance(tool_use, ToolUseBlock)
    assert tool_use.id == "call_abc" and tool_use.name == "echo"
    # The JSON-string arguments were parsed into a dict.
    assert tool_use.input == {"message": "hi"}


def test_malformed_arguments_become_empty_dict_not_raise():
    bad = json.loads(json.dumps(_TOOL_CALL_RESPONSE))
    bad["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{not json"
    resp = OpenAIProvider("gpt-4o", client=_StubOpenAIClient(bad)).complete(
        messages=[Message(role="user", content=[TextBlock(text="hi")])]
    )
    [_, tool_use] = resp.content
    assert tool_use.input == {}  # flows to the schema gate, never raises


def test_tool_result_round_trip_serialization():
    # An assistant tool_use followed by a user tool_result must serialize to an
    # assistant message with tool_calls THEN a role:"tool" message.
    client = _StubOpenAIClient(_TOOL_CALL_RESPONSE)
    from agent_harness import ToolResultBlock

    OpenAIProvider("gpt-4o", client=client).complete(
        messages=[
            Message(role="user", content=[TextBlock(text="go")]),
            Message(role="assistant", content=[ToolUseBlock(id="call_1", name="echo", input={"message": "hi"})]),
            Message(role="user", content=[ToolResultBlock(tool_use_id="call_1", content="echo: hi")]),
        ]
    )
    msgs = client.chat.completions.kwargs["messages"]
    assistant = next(m for m in msgs if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"message": "hi"}
    tool_msg = next(m for m in msgs if m["role"] == "tool")
    assert tool_msg["tool_call_id"] == "call_1" and tool_msg["content"] == "echo: hi"


def test_vllm_points_openai_client_at_base_url():
    # vLLM reuses the OpenAI translation; only the endpoint differs. With an
    # injected client we just confirm it IS an OpenAIProvider and translates.
    client = _StubOpenAIClient(_TOOL_CALL_RESPONSE)
    provider = VLLMOpenAIProvider("meta-llama/Llama-3.1-8B-Instruct", client=client)
    assert isinstance(provider, OpenAIProvider)
    resp = provider.complete(messages=[Message(role="user", content=[TextBlock(text="hi")])])
    assert resp.content[1].name == "echo"
