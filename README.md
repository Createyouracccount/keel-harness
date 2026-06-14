# agent-harness

A portable, provider-agnostic agent harness. It re-implements the tool-call
enforcement patterns extracted (as a spec, not as code) from an analysis of a
production coding-agent harness:

1. **Content-block loop control** — the loop continues iff the response
   contains a `tool_use` block; `stop_reason` is treated as unreliable and
   never branched on.
2. **Error-as-tool-result** — unknown tools, schema failures, semantic
   failures, hook denials, permission denials, and execution crashes all
   become `is_error` tool_results fed back to the model. Nothing raises.
3. **Schema gate** — every input is validated against the tool's Pydantic
   model before execution; failures carry a corrective hint.
4. **Pre-execution pipeline** — schema → semantic validate → pre-tool hooks
   (allow / deny / rewrite) → permission rules (`deny > ask > allow`).
5. **Fail-closed forced calls** — `forced_tool_call()` forces a tool via
   `tool_choice` and returns your safe default on any deviation.
6. **Invariant repair** — orphaned `tool_use` blocks get synthetic
   `tool_result`s so the provider's message contract is never violated.
7. **Guards** — output truncation, max-turns ceiling, per-hook timeouts.

## Install

```bash
pip install -e .            # core (pydantic only)
pip install -e '.[bedrock]' # + AWS Bedrock adapter (boto3)
pip install -e '.[dev]'     # + pytest
```

## Contracts

- **Provider** (`agent_harness.provider.Provider`): one sync method —
  `complete(*, messages, system, tools, tool_choice, max_tokens) -> ModelResponse`.
  Implement it to plug in any LLM backend. `BedrockClaudeProvider`
  (`agent_harness.adapters.bedrock`) is the shipped reference adapter; it is
  the only module allowed to import boto3 (enforced by `tests/test_boundary.py`).
- **Tool** (`agent_harness.Tool`): subclass with `name`, `description`,
  `input_model` (a Pydantic model), optional `validate_input(parsed, ctx)`
  returning an error string to reject, and `execute(parsed, ctx)` which may
  raise freely — the pipeline converts exceptions to `is_error` results.
- **PreToolHook**: any callable `(tool_name, tool_input, ctx) -> Allow | Deny(reason) | Rewrite(new_input)`.
  Rewritten input re-enters the schema and semantic gates. Hook crashes and
  timeouts are fail-open (only an explicit `Deny` blocks).
- **PermissionRule**: `evaluate(tool_name, tool_input) -> 'allow' | 'deny' | 'ask' | None`.
  Precedence is `deny > ask > allow` regardless of registration order;
  `ask` with no configured handler resolves to deny (fail-closed).
  `NamePatternRule(pattern, behavior)` covers the common glob case.

## Wire your own (quickstart)

```python
from agent_harness import Harness, NamePatternRule
from agent_harness.adapters.bedrock import BedrockClaudeProvider

harness = Harness(
    provider=BedrockClaudeProvider("global.anthropic.claude-sonnet-4-6"),
    tools=[MyTool()],                                  # your Tool subclasses
    permission_rules=[NamePatternRule("delete_*", "deny")],
    system="You are a careful assistant.",
)
result = harness.run("Do the thing.")                  # -> RunResult
print(result.status, result.last_text)
```

For tests, swap the provider for `agent_harness.testing.FakeProvider`
(scripted responses, records every request) — zero network, zero cost.

## Not ported, deliberately

App-specific machinery from the analyzed harness is out of scope: the TUI and
rendering layer, session persistence/resume, prompt caching, context
compaction, the LLM-based permission classifier ("auto mode"), Stop-hook
forced continuation, OS-level sandboxing, and telemetry. The seven patterns
above are the model-agnostic core; everything else is product, not harness.
