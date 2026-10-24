# lmpool

Reusable request settings use public `RequestOptions` and
`RequestPreferenceOptions`: layer explicit values with `overlay(...)`, inspect
`supplied_fields` / `to_config_dict()`, and `apply(...)` to a normal
`CompletionRequest`. Omission, null, false and empty lists retain their meanings.
The [configuration guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool/docs/guide.md#4-configure-execution-and-extend-providers)
also covers the core-owned request catalogue and generated consumer schemas.

Provider connections use public immutable `ConnectionBinding`, `ConnectionDescriptor`
and `SecretRef` values. `lmpool.config.resolve_pool_connections` resolves profiles
and public endpoint defaults from explicit inputs; it constructs no clients and
reads no credential values. Online, decision and batch dispatch bind by model,
while aliases share canonical account/deployment quota. See the
[workspace connection examples](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/guide.md#7-preview-workspace-configuration).

[User guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool/docs/guide.md)

References: [pool/request configuration](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool/docs/configuration.md),
[integration and extensions](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool/docs/integration.md),
[application logging](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool/docs/logging.md)
and [CLI dispatcher](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool/docs/cli.md).

The pool: a capacity-aware online completion library. Typed requests in,
planned and executed across your configured deployments, with retry,
failover, circuit breaking, cost accounting, and structured output
validation.

- `OnlinePool.complete(request, validate_result=...)` is the one-call
  surface; `pool.explain(request)` plans without calling anything.
- `OnlinePool.decide(DecisionCall(...))` answers typed questions through a
  decision-capable provider; see the [decision guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool/docs/guide.md#7-typed-decisions)
  and [System One setup](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-providers/docs/system_one.md).
- Planning works from configuration alone (`additional_input_capacity_from_config`,
  `build_estimator`) without credentials or provider clients. The heuristic
  tokenizer works offline; the default tiktoken estimator may download its
  encoding on first use if it is not cached.
- Provider identity is a validated identifier resolved by an instance-owned
  `ProviderRegistry`; bring your own provider adapter (or discover installed
  ones via the `lmpool.providers` entry-point group) — no core patch.
- Capability contracts (`lmpool.contracts`) define small structural
  protocols: completion, budgeting, provider calls, checkpoints.

Install `lmpool-providers[anthropic]`, set `ANTHR_API_KEY` (or `ANTHROPIC_API_KEY`), then
use `provider: anthropic` and your Claude model ID in an online pool. The
[Claude Haiku 5.5 pool template](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool/docs/templates/anthropic_pool.yaml)
is a starting point; for runnable end-to-end walkthroughs see the
[notebooks](https://github.com/hosamsh/lmpool/blob/master/examples).

The native adapter uses the pool's retry policy, reports token usage, and
closes owned SDK clients. Anthropic structured schemas require
`additionalProperties: false` on objects. Omit `temperature` for current
Claude models. Batch pools (`lmpool-batch`) use Anthropic's Message Batches
API through the same adapter.

```
uv add lmpool "lmpool-providers[openai]"
```

`lmpool.documents` provides strict `load_document`, `parse_json`, `parse_yaml`
and `parse_jsonl` APIs with typed `DocumentLimits`. Unknown fields survive;
duplicate keys, cycles and non-finite values fail explicitly. For several
application-selected files, pass one instance-owned
`DocumentReadBudget(max_total_bytes=...)` as `read_budget=` to each
`load_document` call. The aggregate ceiling is checked against the open file
and bounded actual reads, including growth after the initial size check.
Each logical load counts again; callers deduplicate selected paths when needed.
This explicit-file API accepts regular-file symlinks and provides resource
limits; source-root confinement belongs to the durable source resolver.

For provider batch execution see [lmpool-batch](https://github.com/hosamsh/lmpool/tree/master/packages/lmpool-batch); for
resilience primitives alone see [lmpool-resilience](https://github.com/hosamsh/lmpool/tree/master/packages/lmpool-resilience).

Core owns the lightweight `lmpool` CLI dispatcher. Install `lmpool-runs` for
lifecycle commands or `lmpool-calibration` for `lmpool calibration`. Base help
works with core alone. Production adapters are installed separately through
[lmpool-providers](https://github.com/hosamsh/lmpool/tree/master/packages/lmpool-providers).
