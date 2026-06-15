# Keel

**A portable, fail-closed harness for LLM agent tool-call loops.**

Keel is the keel of your agent: the structural spine that keeps the tool-call
loop upright no matter what the model, the tools, or the network do. It is
**provider-agnostic** and built on one rule — *nothing inside the loop is
allowed to throw*. Bad schemas, unknown tools, hook denials, permission
rejections, and crashing tool code all become structured results the model can
recover from, never exceptions that kill the run.

It re-implements the tool-call enforcement patterns extracted (as a spec, not as
code) from an analysis of a production coding-agent harness:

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
pip install keel-harness              # core (pydantic only)
pip install 'keel-harness[bedrock]'   # + AWS Bedrock adapter (boto3)
pip install 'keel-harness[openai]'    # + OpenAI / vLLM adapter
pip install 'keel-harness[gemini]'    # + Google Gemini adapter
```

Or from source:

```bash
pip install -e '.[dev]'               # editable + pytest
```

The package installs as `keel-harness`; you import it as `keel`.

## Contracts

- **Provider** (`keel.provider.Provider`): one sync method —
  `complete(*, messages, system, tools, tool_choice, max_tokens) -> ModelResponse`.
  Implement it to plug in any LLM backend. `BedrockClaudeProvider`
  (`keel.adapters.bedrock`) is the shipped reference adapter; it is
  the only module allowed to import boto3 (enforced by `tests/test_boundary.py`).
- **Tool** (`keel.Tool`): subclass with `name`, `description`,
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

## Quickstart

```python
from keel import Harness, NamePatternRule
from keel.adapters.bedrock import BedrockClaudeProvider

harness = Harness(
    provider=BedrockClaudeProvider("global.anthropic.claude-sonnet-4-6"),
    tools=[MyTool()],                                  # your Tool subclasses
    permission_rules=[NamePatternRule("delete_*", "deny")],
    system="You are a careful assistant.",
)
result = harness.run("Do the thing.")                  # -> RunResult
print(result.status, result.last_text)
```

For tests, swap the provider for `keel.testing.FakeProvider`
(scripted responses, records every request) — zero network, zero cost.

## Not in scope, deliberately

App-specific machinery from the analyzed harness is out of scope: the TUI and
rendering layer, session persistence/resume, prompt caching, context
compaction, the LLM-based permission classifier ("auto mode"), Stop-hook
forced continuation, OS-level sandboxing, and telemetry. The seven patterns
above are the model-agnostic core; everything else is product, not harness.

## License

MIT — see [LICENSE](LICENSE).
