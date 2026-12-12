# `lmpool` user guide

[Guide index](../../../README.md) · [Setup](../../../.process/SETUP.md) · [Glossary](../../../.process/SETUP.md#terms)

Contents: [1. Install and configure a pool](#1-install-and-configure-a-pool) · [2. Plan, complete, and close](#2-plan-complete-and-close) · [3. Grow to multipart and structured work](#3-grow-to-multipart-and-structured-work) · [4. Configure execution and extend providers](#4-configure-execution-and-extend-providers) · [5. Streaming and timeouts](#5-streaming-and-timeouts) · [6. Selection, splitting, and cost limits](#6-selection-splitting-and-cost-limits) · [7. Typed decisions](#7-typed-decisions) · [Troubleshooting and next steps](#troubleshooting-and-next-steps)

`lmpool` builds **online** capacity-aware completion pools. It plans requests,
selects eligible deployments, schedules within quotas, retries and fails
over, validates output, and accounts for usage and cost.

## 1. Install and configure a pool

```bash
uv add lmpool "lmpool-providers[openai]"
export OPENAI_API_KEY=...  # needed for the OpenAI adapter
```

Save `pool.yaml` (adjust deployment limits and pricing to your account):

<!-- doc-test: pool=pool.yaml -->
```yaml
kind: online
models:
  - name: primary
    provider: openai
    model: gpt-4o-mini
    limits: {context_window: 128000, max_output_tokens: 16384, max_parallel_requests: 2}
    pricing: {input_per_1m: 0.15, output_per_1m: 0.60}
policy: {objective: cheapest}
tokenization: {kind: heuristic, chars_per_token: 4}
```

The example uses an offline heuristic tokenizer. Omit `tokenization` for the
default `tiktoken` estimator; its encoding may be fetched on first use.
Pool YAML supports `${VAR}` and `${VAR:-default}` interpolation; missing
required variables fail during load. Python applications export credentials
before constructing provider backends. `load_pool` rejects `kind: batch`;
use [lmpool-batch](../../lmpool-batch/docs/guide.md) for that engine.
Before enabling application SDK/HTTP logs, follow
[Protect application logs](logging.md#protect-application-logs) to keep URL
credentials and SDK debug bodies out of shared log destinations.

## 2. Plan, complete, and close

Save `complete.py` beside `pool.yaml`. This is a complete script; running it
makes one live provider request. Later Python blocks are cumulative fragments
for an async application: reuse the imports here inside your own `main()`.

<!-- doc-test: script=complete.py -->
```python
import asyncio
import sys
from lmpool import CompletionRequest, Message, load_pool

async def main():
    async with load_pool("pool.yaml") as pool:
        request = CompletionRequest(
            messages=(Message.user("Summarize the purpose of a library in one sentence."),),
            max_output_tokens=100,
        )
        preview = pool.explain(request)  # eligible models, fit, token/cost forecast
        response = await pool.complete(request)
        sys.stdout.write(response.content + "\n")
        return response

if __name__ == "__main__":
    response = asyncio.run(main())
```

```bash
uv run python complete.py
```

Example text: `A library packages reusable functions for applications.` Wording
varies. Inspect `response.content` first, then `response.usage` and
`response.cost` (computed from your configured prices). Multipart accepted
outputs are keyed by part ID in `response.items`.

Use `pool.plan(request)` for the execution plan and
`pool.additional_input_capacity(fixed_messages=...)` to size additional
input against fixed messages. Planning from configuration alone is available
through `load_pool_config`, `build_estimator`, and
`lmpool.pool.additional_input_capacity_from_config`; it needs no provider call. `pool.explain(request)` plans without sending a request.

## 3. Grow to multipart and structured work

<!-- doc-test: run -->
```python
import json
from lmpool import Part, StructuredOutputSpec

request = CompletionRequest(
    messages=(Message.system("Return a JSON label: positive or negative."),),
    parts=(Part(id="a", content="Great service"), Part(id="b", content="Late delivery")),
    max_output_tokens=100,
    response_format=StructuredOutputSpec(
        name="label", schema={"type": "object", "properties": {
            "label": {"type": "string"}}, "required": ["label"],
            "additionalProperties": False},
    ),
)
def validator(part_id: str | None, content: str) -> str | None:
    try:
        label = json.loads(content)["label"]
    except (ValueError, KeyError, TypeError):
        return "Expected JSON with a label"
    return None if label in {"positive", "negative"} else "Unexpected label"

async with load_pool("pool.yaml") as pool:
    response = await pool.complete(request, validate_result=validator)
labels = {part_id: item.content for part_id, item in response.items.items()}
```

Here `validator(part_id, content)` is your callable returning an error string
for rejected output or `None` for acceptance. Multipart results live in
`response.items`. To allow oversized parts to split and reduce, set
`splittable=True` on the request or a `Part`; use part metadata `split` to
select text, Markdown, CSV, JSONL, or a registered splitter. A
`RequestPreferences` value can rank preferred models and set call timeouts.
A large input becomes chunks and a reduction across the eligible models, a
missing deployment triggers provider failover, and
`RequestPreferences(stream_transport=True)` receives the final assembled
response from a streamed transport.

## 4. Configure execution and extend providers

Use `RequestOptions` for reusable request defaults and explicit overrides.
It records which fields were supplied, including nested preferences, before
producing a normal `CompletionRequest`:

<!-- doc-test: run -->
```python
from lmpool import RequestOptions, RequestPreferenceOptions

defaults = RequestOptions(
    max_output_tokens=2048,
    preferences=RequestPreferenceOptions(timeout_seconds=30, stream_transport=True),
)
options = defaults.overlay(RequestOptions.from_mapping({
    "max_output_tokens": None,
    "temperature": 0,
    "preferences": {"stream_transport": False},
}))
configured = options.apply(CompletionRequest(messages=(Message.user("Summarize this."),)))
assert configured.max_output_tokens is None
assert configured.temperature == 0
assert configured.preferences.timeout_seconds == 30
assert configured.preferences.stream_transport is False
```

Layers apply from lower to higher priority. Omitted fields inherit; explicit
`null` clears an output cap to the existing per-model reservation
`min(1024, model max)`, and a supplied integer remains a required cap.
Temperature `0`, streaming `false`, and an empty preferred-model list retain
their explicit meanings. Preference objects merge by field; lists and opaque
metadata replace their previous values. Use `RequestPreferenceOptions` for
layering and `RequestPreferences` for final runtime values.

`to_config_dict()` preserves supplied fields and produces JSON-compatible
data. Parsing preserves unknown JSON fields in frozen `extra` mappings;
`unconsumed_paths()` reports them, and `apply()` rejects them. A consumer can
declare a supported subset through `require_supported(...)` or the parser's
`supported_fields=` argument. `request_settings()` and
`request_options_schema()` in `lmpool.request_options` expose the same owner's
domains, defaults, units and capture metadata; the schema can describe that
consumer's supported subset. Annotation jobs support output cap, temperature
and preferences. Direct pools consume `PoolConfig.request_defaults`; explicit
request leaves win, including null and falsy values. Workspace YAML/env,
execution/planning/decision policies and reduction instructions are described
in [pool and request configuration](configuration.md).

For direct Python use, add this block to `pool.yaml` (keep its existing models):

```yaml
request_defaults:
  max_output_tokens: 256
  preferences: {timeout_seconds: 30}
execution: {capacity_wait_timeout_seconds: 60}
planning: {max_reduce_levels: 2}
```

The pool applies those defaults during planning and execution. Python can
construct the same typed configuration without editing the file:

<!-- doc-test: run -->
```python
from dataclasses import replace
from lmpool.config import load_pool_config
from lmpool.pool import build_pool
from lmpool import RequestOptions, RequestPreferenceOptions

config = replace(
    load_pool_config("pool.yaml"),
    request_defaults=RequestOptions(
        max_output_tokens=256,
        preferences=RequestPreferenceOptions(timeout_seconds=30),
    ),
)
async with build_pool(config) as pool:
    inherited_plan = pool.plan(CompletionRequest(messages=(Message.user("Summarize this."),)))
    cleared_plan = pool.plan(CompletionRequest(
        messages=(Message.user("Summarize this."),), max_output_tokens=None,
    ))
assert inherited_plan.work_units[0].candidate_assignments[0].estimated_output_tokens == 256
assert cleared_plan.work_units[0].candidate_assignments[0].estimated_output_tokens == 1024
```

The explicit `None` clears the inherited cap; omitting it inherits 256. The
1024 fallback fits this guide's model. A model with a lower output maximum uses
that maximum instead. Direct `load_pool` / `build_pool` do not discover workspace
files or consume `LMPOOL__...` defaults; resolve those explicitly through runs
when needed. `request_defaults` configures completions; use
`decision_defaults.output_reserve_tokens` for the decision output reservation.
The reserve defaults to 256 tokens and must fit a candidate's
`limits.max_output_tokens`; estimated input plus reserve must fit its context
and TPM limits. Candidates that cannot fit are skipped, and a call with no
fitting model fails locally with `CapacityTimeoutError`. Adjust the reserve
for the expected answers. This is an admission estimate and does not set a
provider-enforced output-token cap.

| Need | Configure or call |
|---|---|
| Selection and cost | `policy.objective` (`balanced`, `cheapest`, `fastest`, `round_robin`), `max_estimated_cost`, `cost_bound` |
| Capacity and splitting | Model `limits`, `quota_group`, `policy.allow_splitting`, `split_strategy`, `max_parallel_subrequests` |
| Recovery from provider failures | Pool `retry` and `circuit_breaker` blocks; both use `lmpool-resilience` |
| Shared quotas | Pass one `PoolRuntime` as `runtime=` to pools targeting the same deployment |
| Traces | Pool `trace_config`; use a `JobTraceRecorder` for custom recording |
| Providers | Built-in `openai`, `azure_openai` and `anthropic`, or a `ProviderAdapter` in an instance-owned `ProviderRegistry`; installed plugins use `lmpool.providers` entry points |

File traces omit content by default: string `content`, `text` and `system` fields,
raw provider metadata and error messages are redacted. Set
`trace_config.capture_content: true` to record them. This setting does not govern durable run storage,
exports, custom recorders, arbitrary metadata fields or application logging.

Acceptance validators run on worker threads. Keep callbacks thread-safe;
cancelling acceptance prevents a late result from being accepted, while a
callback already running on a thread may finish its own work.

Built-in OpenAI/Azure and Anthropic SDK errors expose operational diagnostics
(exception type, model and HTTP status) with typed provider codes and retry
hints, without copying native error bodies into their messages. Standard
traceback formatting suppresses the native exception; explicitly inspecting
its Python exception context can still reveal raw SDK diagnostics. The shared
System One adapter suppresses native transport exception context
in standard tracebacks. Application-owned SDK/HTTP logging is separate: request
URLs can include query credentials, and debug logs can include bodies. Use
header/environment authentication and attach `SDKHTTPLogFilter` to every
application handler whose output is shared:

```python
import logging
from lmpool.logging import SDKHTTPLogFilter

handler = logging.StreamHandler()
handler.addFilter(SDKHTTPLogFilter())
logging.basicConfig(level=logging.INFO, handlers=[handler])
```

For an already configured application, add the filter to each existing handler
(including file, queue and telemetry handlers). Attach it to handlers, since
filters on a root logger do not filter records propagated from child loggers.
The filter suppresses all levels from `openai`, `anthropic`, `httpx`, `httpx2`,
`httpcore`, `httpcore2` and their child loggers, including SDK error/debug records.
Application and `lmpool` logs are unchanged. Importing the library does not change
application logging. Unfiltered destinations and other provider/HTTP logger
namespaces remain application-controlled; configure them separately.
The shared [logging setup](logging.md#protect-application-logs) also shows how
to protect existing framework handlers and queued logging before records leave
the application process.

SDK clients created by the maintained adapters disable native retries so the
pool owns retry limits and request accounting. Injected clients keep their
own settings; configure them with `max_retries=0` for the same behavior.
Batch status snapshots retain error counts without raw provider error bodies.

Pool construction can take a typed config via `lmpool.pool.build_pool(config)`
and injected backends for custom providers. Provider capability mismatches
and invalid configuration raise typed errors before dispatch. The
[developer guide](integration.md) covers extension contracts and
config-only planning in more depth.

For Anthropic, set `ANTHR_API_KEY` or `ANTHROPIC_API_KEY`, configure
`provider: anthropic`, and use a Claude model ID. The
[pool template](templates/anthropic_pool.yaml)
uses `claude-haiku-5-5`, the latest Haiku as of October 13, 2026, with a
conservative context cap that stays within the lower prompt price tier.
Check model IDs, limits and prices against the
[Anthropic model reference](https://platform.claude.com/docs/en/models/haiku-5-5/overview)
before changing that cap or model. The heuristic tokenizer is an estimate;
configure a provider-specific tokenizer plugin when exact budgets matter.
Use explicit structured schemas with `additionalProperties: false` on every
object; the adapter sends them through native `output_config.format`, with
the pool's usual local validation. Omit `temperature` on current Claude
models; an explicitly requested unsupported value fails at the provider.
This adapter also supports provider batch execution through the Message Batches
API; use the [Anthropic batch configuration](../../lmpool-batch/docs/guide.md#anthropic-message-batches)
with the batch engine.

## 5. Streaming and timeouts

`stream_transport=True` uses streaming when the backend implements it. The
pool returns one assembled `CompletionResponse` after the call finishes;
it does not expose a stream of tokens to your application.

| `RequestPreferences` field | Use |
|---|---|
| `preferred_model_names` | Rank eligible completion models by pool name; this is a preference, not a hard eligibility restriction |
| `timeout_seconds` | Set a deadline for each provider attempt |
| `stream_transport` | Request streamed transport from a supporting backend |
| `first_chunk_timeout_seconds` | Bound the wait for the first streamed chunk |
| `metadata` | Preserve application-specific preference data |

<!-- doc-test: run -->
```python
from lmpool import CompletionRequest, Message, RequestPreferences, load_pool

request = CompletionRequest(
    messages=(Message.user("Explain retry and failover in one sentence."),),
    max_output_tokens=100,
    preferences=RequestPreferences(
        stream_transport=True,
        first_chunk_timeout_seconds=15,
        timeout_seconds=60,
    ),
)
async with load_pool("pool.yaml") as pool:
    response = await pool.complete(request)
```

`timeout_seconds` bounds each provider attempt, including streamed calls.
`first_chunk_timeout_seconds` bounds only the wait for the first streamed
chunk; the earlier of the two deadlines applies until it arrives. Both
defaults are `None`, so set them when your application needs a deadline.
The first-chunk limit has no effect on a non-streaming backend.

Before the first chunk, a transient failure can retry the same candidate
under the pool's retry policy. After the first chunk, an interruption carries
partial output as `StreamInterruptedError.partial_content` and reported usage;
that candidate is not retried. The pool may fail over to another eligible
model, and reported usage from the interrupted attempt contributes to cost.
Partial text is not an accepted result. Exhaustion can raise
`RetryExhaustedError` with recorded failures; when every candidate fails with
the same supported typed error, the pool surfaces that error directly.
An exhaustion message reports actual total/per-candidate attempts and the last
typed operational failure. Errors caused by foreign SDK/transport exceptions
are summarized by type; their bodies and full cause chains remain in the
exception's `failures` for explicit inspection. Treat those objects as sensitive
diagnostic evidence rather than writing them wholesale to shared logs.
The per-attempt deadlines do not bound
the total time spent waiting for capacity, backing off, and trying candidates.

## 6. Selection, splitting, and cost limits

Policy fields belong inside the pool's `policy:` block. This example extends
the earlier pool configuration:

```yaml
policy:
  objective: balanced
  allow_splitting: true
  split_strategy: throughput
  max_parallel_subrequests: 4
  max_estimated_cost: 0.05
  cost_bound: pessimistic
```

| Option | Behavior |
|---|---|
| `objective: balanced` (default) | Weighs quality, latency, price, and capacity when selecting completion models |
| `objective: cheapest` | Prioritizes estimated price; it does not split already-fitting parts for throughput |
| `objective: fastest` | Prioritizes the latency/capacity estimate |
| `objective: round_robin` | Rotates scheduling across eligible models |
| `split_strategy: fit_only` (default) | Splits an oversized part when splitting is permitted |
| `split_strategy: throughput` | May also split a fitting part when the planner estimates a throughput benefit; small inputs, structured responses, and disabled parallelism do not qualify |
| `cost_bound: pessimistic` (default) | Checks `max_estimated_cost` against the costliest eligible assignment estimate |
| `cost_bound: optimistic` | Checks the cheapest assignment estimate; choosing or failing over to a more expensive model may exceed that estimate |

Splitting requires `policy.allow_splitting` and permission on the request or
part (`splittable=True`). Chunk outputs are reduced into the part result;
extra chunk/reduction calls can increase cost. `max_parallel_subrequests`
bounds the planner's subrequest parallelism, while model limits still govern
actual concurrent calls. Use `pool.explain(request)` to inspect decisions and
cost estimates before execution.

`max_estimated_cost` is a planning limit, expressed in the same currency as
your model pricing. It is not a hard cap on money spent: retries, rejected
outputs, token-estimation error, and provider pricing can change actual cost.
`ModelPricing.cached_input_per_1m` optionally prices reported cache-hit tokens;
omitting it uses the normal input price. `cache_write_input_per_1m` prices
prompt-cache writes for providers that bill them above input; when it is set,
cold estimates price the shared prefix at that rate, so a plan that passes its
budget cannot be exceeded by the first call's cache write. Cost estimates
require prices and limits that match your account.

### Comparing cache savings

For a Python online pool using `objective: cheapest`, compare a multipart
request before execution. Use the pool model name and a measured hit rate
for repeated shared instructions after the first call. For example, if
80% of later calls reuse the full prefix on a model named `fast`:

```python
from decimal import Decimal
from lmpool.cache_routing import CacheRouting

routing = CacheRouting({"fast": Decimal("0.8")})
report = routing.compare(pool.plan(request))
print(report.baseline_cost, report.proposed_cost, report.estimated_savings)
# Optional. Set once before serving requests on this pool.
pool.scheduler.cache_routing = routing
```

The comparison groups parts and chunks with identical messages and eligible
model names. It compares the usual cheapest cold choices with keeping each
group on one model. Both estimates charge the first call per model in each
group at the cold price, including configured writes. Unlisted models get
zero assumed hits. Single requests and reductions use cold estimates.
On resume, routing assumes a cold start for unfinished work. Pass
`completed_unit_ids` to `compare` to exclude accepted units from both totals.

Configure provider caching and prices separately. Routing can change which
eligible model answers. If the hit rate is lower than expected, the higher
cold price can cost more than ordinary cheapest scheduling. Concurrent starts,
expiry, capacity fallback and retries can reduce savings. Check provider usage
before relying on projected savings. Routing is off by default, applies only
to online cheapest scheduling and stays off with an optimistic cost limit.
It leaves plan order, budget checks and failover intact. Set
`pool.scheduler.cache_routing = None` to disable it.

## 7. Typed decisions

`OnlinePool.decide(DecisionCall(...))` answers named boolean, closed-choice,
and ordered-rubric questions through a decision-capable provider. Install
`lmpool-providers[system-one]` and select the endpoint and authentication in the
[System One guide](../../lmpool-providers/docs/system_one.md). Complete examples cover
[TypeSafe/Jev](../../lmpool-providers/docs/typesafe.md#use) and
[Microsoft Decision](../../lmpool-providers/docs/microsoft_decision.md#use).
The normal online loader accepts its pool configuration.

Decisions share health, capacity accounting, retry/failover, and resource
ownership with completions. They return a `DecisionResult` with typed answers,
actual model identity, usage, cost, latency, and raw provider metadata.
Set `timeout_seconds=` and optionally `max_attempts=` on `pool.decide`.
Eligible decision models are ordered by quality then name; completion policy
objectives, multipart planning, splitting, and streaming do not apply.
Without a decision-capable backend, the operation raises
`ProviderCapabilityError`. Durable decision jobs and annotation decision tasks
are not currently implemented. The
[developer guide](integration.md#decision-provider-extensions) explains
custom decision adapters.

## Troubleshooting and next steps

| Symptom | Inspect | Next action |
|---|---|---|
| Planning rejects a request | `pool.explain(request)` eligibility, capacity and cost reasons | Reduce input/output budget, allow supported splitting, or configure a model that fits |
| Completion fails or is partial | Typed exception or `response.failures` alongside `response.items` | Correct permanent failures before retrying; keep accepted items visible |
| Provider capability unavailable | Model/provider configuration and requested operation | Use an adapter supporting completion, batch or decisions as appropriate |

For durable jobs only, see [worker and run recovery](../../lmpool-runs/docs/cli.md#6-troubleshooting-and-recovery).

[Guide index](../../../README.md) · [Next: durable jobs](../../lmpool-runs/docs/guide.md)
