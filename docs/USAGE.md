# agent-harness — Usage Guide

The harness core is provider-agnostic: it depends only on the `Provider`
protocol and a set of neutral content blocks. You wire tools, hooks, and
permission rules once, then swap the backend by swapping one constructor.

## Install per backend

The core needs only `pydantic`. Each provider SDK is an optional extra so you
install only what you use.

```bash
pip install -e .                # core only (pydantic)
pip install -e '.[bedrock]'     # AWS Bedrock        -> boto3
pip install -e '.[openai]'      # OpenAI             -> openai
pip install -e '.[gemini]'      # Google Gemini      -> google-genai
pip install -e '.[vllm]'        # vLLM / OpenAI-compatible -> openai (use base_url)
```

SDK package names (verified 2026-06-14): `boto3`, `openai`, `google-genai`
(imported as `from google import genai`). vLLM ships no SDK of its own — it
serves an OpenAI-compatible endpoint, so you use the `openai` SDK with a
`base_url`.

## Switch providers in one line

The consumer code is **identical** across backends. Only the `provider=`
argument changes:

```python
from agent_harness import Harness, NamePatternRule

common = dict(
    tools=[MyTool()],
    permission_rules=[NamePatternRule("delete_*", "deny")],
    system="You are a careful assistant.",
)

# --- pick ONE backend ---
from agent_harness.adapters.bedrock import BedrockClaudeProvider
harness = Harness(provider=BedrockClaudeProvider("global.anthropic.claude-sonnet-4-6"), **common)

from agent_harness.adapters.openai_chat import OpenAIProvider
harness = Harness(provider=OpenAIProvider("gpt-4o"), **common)

from agent_harness.adapters.gemini import GeminiProvider
harness = Harness(provider=GeminiProvider("gemini-2.5-flash"), **common)

from agent_harness.adapters.vllm import VLLMOpenAIProvider
harness = Harness(
    provider=VLLMOpenAIProvider("meta-llama/Llama-3.1-8B-Instruct",
                                base_url="http://localhost:8000/v1"),
    **common,
)

result = harness.run("Do the thing.")   # same RunResult shape for all of them
```

Each adapter translates the neutral request/response to and from its
provider's wire format internally — OpenAI's JSON-string `arguments`, Gemini's
`functionCall` parts and `"model"` role, Anthropic's `tool_use` blocks. The
core never sees any of it.

## Real-world wiring: a QA / retrieval pipeline (runs offline)

One custom retrieval `Tool`, one permission rule, and a `forced_tool_call`
structured judge verdict. Uses `FakeProvider` so it executes with no network
and no keys.

```python
from pydantic import BaseModel, ConfigDict
from typing import Literal

from agent_harness import (
    Harness, Tool, ToolContext, NamePatternRule, forced_tool_call,
)
from agent_harness.testing import FakeProvider, text_response, tool_use_response


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str

class SearchDocsTool(Tool):
    name = "search_docs"
    description = "Search the knowledge base; returns the top snippet."
    input_model = SearchInput
    def execute(self, parsed: SearchInput, ctx: ToolContext) -> str:
        # WHY a stub corpus: keeps the example offline; swap for your retriever.
        corpus = {"refund": "Refunds are processed within 5 business days."}
        return next((v for k, v in corpus.items() if k in parsed.query.lower()),
                    "No matching document.")

# 1) Agent loop: retrieve, then answer. Deny any write-ish tool by policy.
agent = Harness(
    provider=FakeProvider([
        tool_use_response("search_docs", {"query": "refund policy"}, text="Searching."),
        text_response("Refunds take 5 business days."),
    ]),
    tools=[SearchDocsTool()],
    permission_rules=[NamePatternRule("delete_*", "deny"), NamePatternRule("write_*", "deny")],
)
answer = agent.run("What is the refund policy?")
print(answer.status, "->", answer.last_text)

# 2) LLM-judge verdict via a FAIL-CLOSED forced tool call. If the judge model
#    answers in prose instead of calling the tool, you get `default`, never a
#    guessed parse.
class Verdict(BaseModel):
    grounded: bool
    reason: str

judge = FakeProvider([tool_use_response("emit_result",
                                        {"grounded": True, "reason": "matches the retrieved snippet"})])
verdict = forced_tool_call(
    judge,
    prompt=f"Is this answer grounded in the docs? Answer: {answer.last_text!r}",
    output_model=Verdict,
    default=Verdict(grounded=False, reason="fail-closed: judge did not return a verdict"),
)
print("verdict:", verdict)
```

## Live smoke tests (require real credentials)

Each is a one-shot real API call. Marked clearly because they cost money and
need keys — the test suite never makes them.

```python
# OpenAI — needs OPENAI_API_KEY
from agent_harness.adapters.openai_chat import OpenAIProvider
print(OpenAIProvider("gpt-4o").complete(
    messages=[Message(role="user", content=[TextBlock(text="say 'ok'")])]).last_text)

# Gemini — needs GEMINI_API_KEY (or GOOGLE_API_KEY)
from agent_harness.adapters.gemini import GeminiProvider
GeminiProvider("gemini-2.5-flash", api_key=os.environ["GEMINI_API_KEY"]).complete(...)

# Bedrock — needs AWS credentials (AWS_PROFILE / role) + Bedrock model access
from agent_harness.adapters.bedrock import BedrockClaudeProvider
BedrockClaudeProvider("global.anthropic.claude-sonnet-4-6", region_name="us-east-1").complete(...)

# vLLM — needs a running server started WITH tool calling enabled:
#   vllm serve <model> --enable-auto-tool-choice --tool-call-parser llama3_json
from agent_harness.adapters.vllm import VLLMOpenAIProvider
VLLMOpenAIProvider("<model>", base_url="http://localhost:8000/v1").complete(...)
```

> **Unverified seam:** the Bedrock adapter's wire shapes are unit-tested against
> an injected stub, but no live Bedrock call has been made in CI (no AWS creds
> assumed). The OpenAI and Gemini adapters are in the same position — verified
> by stub, not yet by a live round-trip. Run the smoke tests above to close
> these seams in your own environment.

## Which backend to pick

**Bedrock (Claude)** — best tool-calling fidelity and the native shape this
harness was modeled on; pick it for production correctness and AWS-resident
data. **OpenAI** — strong tool calling, lowest-friction keys, good when you're
already in the OpenAI ecosystem; note `arguments` arrive as a JSON string
(handled for you, but malformed JSON degrades to an empty-input `is_error`,
which the loop self-corrects). **Gemini** — competitive cost/latency and a long
context window; its `args` are structured (no string parsing) but it reports
`finishReason: STOP` even on a tool call, so detection is by content, not stop
reason. **vLLM / self-hosted** — pick for data residency, cost control, or
offline use; tool-calling fidelity depends on the model + `--tool-call-parser`,
and forced/`required` tool choice may be unsupported by some parsers — in which
case `forced_tool_call` still fails closed to your default rather than guessing.
