# Pool and request configuration

Core owns the shared pool/request contracts. Batch pools consume the shared fields and add their [engine settings](../../lmpool-batch/docs/guide.md#4-advanced-batch-behavior). Runs adds optional [workspace layering](../../lmpool-runs/docs/configuration.md).

## Pool and request settings

The paths below are relative to a pool document, or to
`pool_defaults.common` / `pool_defaults.kinds.online` / `.batch` where supported.
Pool defaults cannot supply `kind` or `models`; a selected pool must declare them.

| Path | Default or required value | When to set it |
|---|---|---|
| `models[].name`, `.provider`, `.model` | Required | Local routing alias, provider identifier and provider model/deployment name |
| `models[].limits` | Context, output and parallel-request limits required | Account capacity; optional `tokens_per_minute` / `requests_per_minute`; `fit_margin` defaults to `0.05` |
| `models[].pricing` | Input/output prices required | Per-million-token cost accounting; add cache and batch rates for those billing paths |
| `models[].quota_group` | `null` | Coordinate deployment aliases sharing the same quota on one runtime |
| `models[].supports_reasoning` | `null` | Set to `false` to omit reasoning controls for this deployment. See [provider mapping](../../lmpool-providers/docs/configuration.md#reasoning-effort). |
| `models[].provider_options` | Empty | Provider-owned behavior, e.g. Anthropic effort/prompt caching; validated by that adapter |
| `policy.objective` | `balanced` | Choose `cheapest`, `fastest` or `round_robin` instead |
| `policy.allow_splitting`, `.split_strategy`, `.max_parallel_subrequests` | `true`, `fit_only`, `32` | Permit splitting with request/part consent; `throughput` may split fitting parts too |
| `policy.max_estimated_cost`, `.cost_bound` | `null`, `pessimistic` | Reject a plan over an estimated budget; `optimistic` uses the cheapest bound. This does not cap actual spend |
| `request_defaults` | No authored defaults | Reusable cap, temperature and preferences; explicit request/job leaves win |
| `execution.capacity_wait_timeout_seconds` | `60` | Online capacity-wait deadline, separate from provider-attempt and transport timeouts |
| `planning.max_reduce_levels` | `2` | Positive maximum reduction depth for split parts |
| `decision_defaults.output_reserve_tokens` | `256` | Online decision output estimate; must fit the candidate's output limit and input-plus-output context/TPM budget. Does not impose a provider output cap; completion defaults do not configure decisions |
| `retry` | Two attempts, failover enabled, zero backoff | Online retry policy: `max_attempts`, `allow_failover`, `backoff_seconds`, `backoff_multiplier`, `max_backoff_seconds`, `jitter_ratio` |
| `circuit_breaker` | Built-in per-model policy | Online failure thresholds/cooldowns; see the [resilience guide](../../lmpool-resilience/docs/guide.md) and schema |
| `tokenization` | `tiktoken`, encoding `o200k_base` | Use `heuristic` for offline estimates: `chars_per_token: 4`, message/reply overheads `4` / `3`; custom tokenizer kinds own their options |
| `trace_config` | Tracing off | Enable file traces with a root; `capture_content` defaults to `false`; set it to `true` to record prompts and outputs. Trace redaction does not redact durable run data |

Place online retry, breaker, capacity-wait and decision defaults in
`pool_defaults.kinds.online`; common pool defaults do not accept those fields.
Batch pools require `models[].batch`; they reject
those online-only blocks and active streaming/request deadlines.

`request_defaults` and `job.request` use this shared request contract:

| Field | Default | Accepted value |
|---|---|---|
| `max_output_tokens` | Owner-specific reservation | Positive integer or `null` to clear an inherited cap |
| `temperature` | `null` | Finite number in `[0, 2]`, subject to provider support; `null` delegates to the provider |
| `reasoning_effort` | `null` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. Use `null` to clear the inherited level. |
| `output_token_expansion.enabled` | `false` | Enable online retries after length truncation. Batch requires a fixed cap. |
| `output_token_expansion.multiplier` | `2.0` | Growth factor from 1.5 through 8. The next cap rounds up to a whole token. |
| `output_token_expansion.max_tokens` | `null` | Optional positive ceiling on expansion, bounded by the deployment output limit. |
| `output_token_expansion.max_expansions` | `2` | From 1 through 5 increases per candidate, independent of transport retries. |
| `preferences.preferred_model_names` | `[]` | Unique pool aliases, ordered as preferences rather than hard eligibility constraints |
| `preferences.timeout_seconds` | `null` | Positive seconds per online provider attempt; `null` removes the deadline |
| `preferences.stream_transport` | `false` | Boolean; the final response is assembled before return |
| `preferences.first_chunk_timeout_seconds` | `null` | Positive seconds for the first streamed chunk; only applies to streaming |
| `preferences.metadata` | `{}` | Inert JSON-compatible application data |
