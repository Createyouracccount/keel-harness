"""Mechanical conformance to the design invariants (I-1..10) from
하네스엔진_설계원칙_실전교훈_2026_06_15.md. Test names reference invariant IDs so
conformance is checked, not claimed. Bucket-A tests PROVE existing enforcement;
bucket-B tests prove the newly-added enforcement.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

import keel
from keel import (
    Complete,
    CriteriaValidationError,
    Harness,
    Incomplete,
    NamePatternRule,
    Tool,
    ToolContext,
    ToolResultBlock,
    forced_tool_call,
    required_tools_called,
    validate_spec_against_schema,
)
from keel.testing import FakeProvider, text_response, tool_use_response

from conftest import EchoTool


# ─── I-1: failure never silently becomes success (bucket A) ──────────────────


def test_inv_1_block_is_error_not_silent_success(echo_tool):
    # A denied tool yields an is_error result; the run is NOT a clean success
    # that hides the block.
    provider = FakeProvider([
        tool_use_response("echo", {"message": "hi"}),
        text_response("ok"),
    ])
    result = Harness(
        provider=provider, tools=[echo_tool],
        permission_rules=[NamePatternRule("echo", "deny")],
    ).run("go")
    [tr] = [b for m in result.messages for b in m.content if isinstance(b, ToolResultBlock)]
    assert tr.is_error is True
    assert echo_tool.executions == []


# ─── I-2: a content-only response is not necessarily completion (bucket B) ───


def test_inv_2_content_only_blocked_by_completion_predicate(echo_tool):
    # Without the predicate, prose-end completes. WITH it, a content-only turn
    # is rejected and the model is pushed to actually call the required tool.
    provider = FakeProvider([
        text_response("Here's my plan: I will echo it."),   # content only, no tool
        tool_use_response("echo", {"message": "hi"}, text="actually doing it"),
        text_response("done"),
    ])
    result = Harness(
        provider=provider, tools=[echo_tool],
        completion_predicate=required_tools_called("echo"),
    ).run("echo hi")
    assert result.ok
    assert echo_tool.executions == ["hi"]      # the predicate forced the call
    assert result.turns == 3                    # content-only turn did NOT end the run


def test_inv_2_predicate_off_keeps_prose_end(echo_tool):
    # Default behavior unchanged: no predicate -> prose ends cleanly.
    provider = FakeProvider([text_response("just an answer")])
    result = Harness(provider=provider, tools=[echo_tool]).run("hi")
    assert result.ok and result.turns == 1


def test_inv_2_required_tools_predicate_completes_when_satisfied(echo_tool):
    provider = FakeProvider([
        tool_use_response("echo", {"message": "x"}),
        text_response("done"),
    ])
    result = Harness(
        provider=provider, tools=[echo_tool],
        completion_predicate=required_tools_called("echo"),
    ).run("go")
    assert result.ok


# ─── I-4: parse/validation failure defaults to SAFE, never a gray retry value ─


def test_inv_4_failure_defaults_safe_not_gray(echo_tool):
    # The 0.70 scar: a side-query parse failure must return the caller's safe
    # default (here an explicit "pass"), never a value that is neither pass nor
    # block and drives infinite retry.
    class Verdict(BaseModel):
        decision: str

    SAFE_PASS = Verdict(decision="pass")  # caller chooses the safe direction
    provider = FakeProvider([text_response("I think it's about 0.76, hard to say.")])
    verdict = forced_tool_call(
        provider, prompt="grade this", output_model=Verdict, default=SAFE_PASS
    )
    assert verdict is SAFE_PASS  # not a parsed/guessed gray value


def test_inv_4_no_numeric_gray_zone_possible():
    # There is structurally no numeric score in the verdict path; the result is
    # either a validated model instance or the discrete default — no 0.7-0.79.
    class Verdict(BaseModel):
        model_config = ConfigDict(extra="forbid")
        passed: bool

    bad = FakeProvider([tool_use_response("emit_result", {"passed": "maybe"})])
    out = forced_tool_call(bad, prompt="x", output_model=Verdict,
                           default=Verdict(passed=True))
    assert out == Verdict(passed=True)


# ─── I-7: finite retry + EXPLICIT non-success terminal state (bucket B) ───────


def test_inv_7_exhaustion_is_not_ok(echo_tool):
    # A model that never stops calling tools must exhaust max_turns and report a
    # NON-ok, explicitly-exhausted terminal state — not a silent success.
    provider = FakeProvider([tool_use_response("echo", {"message": str(i)}) for i in range(10)])
    result = Harness(provider=provider, tools=[echo_tool], max_turns=3).run("loop")
    assert result.status == "max_turns"
    assert result.is_exhausted is True
    assert result.ok is False          # the I-1/I-7 scar guard
    assert result.turns == 3


def test_inv_7_completion_predicate_exhaustion_is_not_ok(echo_tool):
    # If the predicate is never satisfied, the run exhausts as non-ok, never a
    # silent "completed" with empty work.
    provider = FakeProvider([text_response("still just talking") for _ in range(5)])
    result = Harness(
        provider=provider, tools=[echo_tool], max_turns=3,
        completion_predicate=required_tools_called("echo"),
    ).run("go")
    assert result.is_exhausted and not result.ok


def test_inv_7_clean_completion_is_ok(echo_tool):
    provider = FakeProvider([text_response("answer")])
    assert Harness(provider=provider, tools=[echo_tool]).run("hi").ok


# ─── I-9: input validated at trust boundary (A) + criteria checked at reg (B) ─


def test_inv_9_input_validation_loud_not_silent(echo_tool):
    # Missing/extra fields are rejected loudly as is_error, never silently dropped.
    provider = FakeProvider([
        tool_use_response("echo", {"wrong": 1}),
        text_response("retry"),
    ])
    result = Harness(provider=provider, tools=[echo_tool]).run("go")
    [tr] = [b for m in result.messages for b in m.content if isinstance(b, ToolResultBlock)]
    assert tr.is_error and "InputValidationError" in tr.content
    assert echo_tool.executions == []


def test_inv_9_unsatisfiable_criterion_caught_at_registration():
    # A spec that depends on a field the submission can never contain must fail
    # at WIRING time, not retry forever at runtime.
    class SubmissionModel(BaseModel):
        field_a: str                # what the agent can actually produce

    class SpecModel(BaseModel):
        field_a: str
        field_b: str                # absent from SubmissionModel -> unsatisfiable

    with pytest.raises(CriteriaValidationError) as exc:
        validate_spec_against_schema(SpecModel, SubmissionModel)
    assert "field_b" in exc.value.missing


def test_inv_9_satisfiable_criteria_pass_registration():
    class SubmissionModel(BaseModel):
        field_a: str
        field_b: str

    class SpecModel(BaseModel):
        field_a: str

    assert validate_spec_against_schema(SpecModel, SubmissionModel) == []


def test_inv_9_explicit_required_fields_override():
    class SubmissionModel(BaseModel):
        field_a: str

    class SpecModel(BaseModel):
        passed: bool               # output fields differ from graded fields
    # The spec actually reads "field_a"; declared explicitly -> satisfiable.
    assert validate_spec_against_schema(SpecModel, SubmissionModel, required_fields=["field_a"]) == []
    # But if it reads a missing field, it's caught.
    with pytest.raises(CriteriaValidationError):
        validate_spec_against_schema(SpecModel, SubmissionModel, required_fields=["missing_field"])


# ─── I-10: core stages are externally replaceable (bucket A) ─────────────────


def test_inv_10_completion_predicate_is_pluggable(echo_tool):
    # The completion policy itself is a replaceable strategy (I-10): a custom
    # predicate can encode any "done" definition.
    calls = []

    def custom(messages, ctx):
        calls.append(len(messages))
        return Complete()

    provider = FakeProvider([text_response("hi")])
    result = Harness(provider=provider, tools=[echo_tool], completion_predicate=custom).run("go")
    assert result.ok and calls  # the strategy was consulted


# ─── Domain-neutrality as a CI-enforced invariant ────────────────────────────
# Mirrors test_boundary.py (which forbids boto3 in core): the harness package
# must stay free of the QA-domain vocabulary it was derived from. The mechanism
# is generic; the scars that motivated it must not leak into the library.

# Unambiguous domain terms: a plain case-insensitive substring is enough.
_FORBIDDEN_SUBSTRINGS = [
    "judge",
    "narration",
    "reflexive_judge",
    "session_id",
    "verify_result",
    "cert_no",
    "katri",
    "fileresultcd",
]
# Collision-prone terms: word-boundary match so "AUTH" doesn't hit "author" and
# "QA" doesn't hit "equality"/"squad". WHY separate: substring bans here would
# false-positive on ordinary English/identifiers.
_FORBIDDEN_WORDS = [r"\bAUTH\b", r"\bQA\b"]


def _package_py_files() -> list[Path]:
    return list(Path(keel.__file__).parent.rglob("*.py"))


def test_core_is_domain_agnostic():
    # WHY scan the package source (not the tests): the library is the artifact
    # shipped to other domains; this test file legitimately names the terms to
    # ban them, exactly as test_boundary.py names "boto3".
    offenders: list[str] = []
    for path in _package_py_files():
        text = path.read_text(encoding="utf-8")
        lower = text.lower()
        hits = [term for term in _FORBIDDEN_SUBSTRINGS if term in lower]
        hits += [w for w in _FORBIDDEN_WORDS if re.search(w, text)]
        if hits:
            offenders.append(f"{path.name}: {hits}")
    assert offenders == [], f"domain vocabulary leaked into the library: {offenders}"
