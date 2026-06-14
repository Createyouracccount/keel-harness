"""Pattern 5: fail-closed forced tool calls."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from agent_harness import ForcedTool, forced_tool_call
from agent_harness.testing import ExplodingProvider, FakeProvider, text_response, tool_use_response


class Verdict(BaseModel):
    decision: Literal["allow", "deny"]
    reason: str


SAFE_DEFAULT = Verdict(decision="deny", reason="fail-closed default")


def test_forced_call_happy_path_and_forces_tool_choice():
    provider = FakeProvider(
        [tool_use_response("emit_result", {"decision": "allow", "reason": "looks safe"})]
    )
    verdict = forced_tool_call(
        provider, prompt="classify this", output_model=Verdict, default=SAFE_DEFAULT
    )
    assert isinstance(verdict, Verdict)
    assert verdict.decision == "allow"
    # The request must have forced the tool at the API level.
    assert provider.calls[0].tool_choice == ForcedTool("emit_result")
    assert provider.calls[0].tools[0].name == "emit_result"


def test_litmus_d_prose_only_returns_safe_default():
    """LITMUS (d): forced side-query answers in prose -> safe default, never parse."""
    provider = FakeProvider([text_response("I would say this is probably fine to allow.")])
    verdict = forced_tool_call(
        provider, prompt="classify", output_model=Verdict, default=SAFE_DEFAULT
    )
    assert verdict is SAFE_DEFAULT  # the prose was never trusted


def test_schema_invalid_tool_input_returns_default():
    provider = FakeProvider(
        [tool_use_response("emit_result", {"decision": "maybe", "reason": "??"})]
    )
    assert (
        forced_tool_call(provider, prompt="x", output_model=Verdict, default=SAFE_DEFAULT)
        is SAFE_DEFAULT
    )


def test_wrong_tool_name_returns_default():
    provider = FakeProvider([tool_use_response("some_other_tool", {"decision": "allow"})])
    assert (
        forced_tool_call(provider, prompt="x", output_model=Verdict, default=SAFE_DEFAULT)
        is SAFE_DEFAULT
    )


def test_provider_error_returns_default():
    assert (
        forced_tool_call(
            ExplodingProvider(), prompt="x", output_model=Verdict, default=SAFE_DEFAULT
        )
        is SAFE_DEFAULT
    )
