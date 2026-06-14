"""Boundary rule, enforced mechanically: each provider SDK may appear ONLY in
its own adapter module. If this test fails, the core (or a sibling adapter) has
grown a provider dependency — the exact failure this whole task tests for."""

from __future__ import annotations

from pathlib import Path

import pytest

import agent_harness

# token (as it appears in import statements) -> the ONLY filename allowed to use it.
# WHY match import tokens, not bare names: "openai" must not flag the OpenAI-
# compatible vLLM adapter, which legitimately imports from .openai_chat — so we
# look for the SDK import token specifically.
SDK_RULES = {
    "boto3": {"bedrock.py"},
    "from openai": {"openai_chat.py"},  # vllm.py reuses OpenAIProvider, never imports openai
    "import openai": {"openai_chat.py"},
    "google.genai": {"gemini.py"},
    "from google import genai": {"gemini.py"},
}


def _core_files():
    core_dir = Path(agent_harness.__file__).parent
    return core_dir, list(core_dir.rglob("*.py"))


@pytest.mark.parametrize("token,allowed", SDK_RULES.items())
def test_provider_sdk_isolated_to_its_adapter(token, allowed):
    core_dir, files = _core_files()
    offenders = [
        str(path.relative_to(core_dir))
        for path in files
        if path.name not in allowed and token in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], f"{token!r} referenced outside {allowed}: {offenders}"


def test_core_modules_import_without_any_sdk_installed():
    # WHY import the core entrypoint here: it must succeed with only pydantic
    # present (no boto3/openai/google-genai), proving the adapters are opt-in.
    import importlib

    for module in ("agent_harness", "agent_harness.harness", "agent_harness.sidequery"):
        importlib.import_module(module)
