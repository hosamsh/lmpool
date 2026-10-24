# Core integration and extensions

Pool planning, execution callbacks and provider/format contracts belong to core. Start with the [pool guide](guide.md) for ordinary use.

## Pool construction and planning

Pool engine ownership is explicit in Python:

| Pool config | Loader and builder | Capacity helper |
|---|---|---|
| `kind: online` | `lmpool.pool.load_pool` / `build_pool` | `lmpool.pool.additional_input_capacity_from_config` |
| `kind: batch` | `lmpool_batch.pool.load_pool` / `build_pool` | `lmpool_batch.pool.additional_input_capacity_from_config` |

`lmpool.load_pool` is a convenience export for **online** pools. Durable
`lmpool-runs` jobs select the appropriate engine from their recorded pool
config. For config-only planning, use typed values without constructing a
provider client:

```python
from lmpool.config import load_pool_config
from lmpool.planning.estimator import build_estimator
from lmpool.pool import additional_input_capacity_from_config

config = load_pool_config("online-pool.yaml")
estimator = build_estimator(config)
capacity = additional_input_capacity_from_config(
    config, estimator=estimator, fixed_messages=(), max_output_tokens=256,
)
additional_tokens = capacity.failover_safe_tokens
```

For `kind: batch`, import `additional_input_capacity_from_config` from
`lmpool_batch.pool` instead. `pool.explain(request)` gives a structured fit,
model, tokenization, and cost preview; `pool.plan(request)` returns the
execution plan. `PoolRuntime` can be passed explicitly to online pools to
share deployment slot and TPM/RPM accounting. Health remains scoped to each
pool. Close owned pools and runtimes with `await aclose()` or `async with`.

For example, inside an async application with `fast.yaml` and `cheap.yaml`
online pool configurations:

```python
from lmpool import PoolRuntime, load_pool

async with PoolRuntime() as runtime:
    async with load_pool("fast.yaml", runtime=runtime) as fast:
        async with load_pool("cheap.yaml", runtime=runtime) as cheap:
            capacity = fast.additional_input_capacity(fixed_messages=())
```

Pools on one runtime share slots and TPM/RPM budgets for matching provider and
deployment identities. To share a quota across different deployments, declare
the same `quota_group` on each model. Conflicting limits for one deployment
raise `ConflictingQuotaError`.

Injected backends, pools and runtimes are borrowed; the borrower never closes
them. Closing a local handle never cancels a remote provider batch.

## Accepted work and execution observers

`OnlinePool.complete()` plans and executes one request. Use `execute_plan()`
when you need an acceptance callback or attempt observer:

```python
import asyncio
from lmpool import AcceptedUnit

accepted: list[AcceptedUnit] = []

async def on_accepted(unit: AcceptedUnit) -> None:
    accepted.append(unit)  # use durable storage here for crash safety

plan = await asyncio.to_thread(pool.plan, request)
response = await pool.execute_plan(
    request, plan, on_accepted=on_accepted,
    validate_result=validator,  # (part_id, content) -> error string | None
)
```

`initial_completed` takes previously accepted `AcceptedUnit` values when a
caller resumes the same plan. `ExecutionObserver` in
`lmpool.execution.units` has **async** hooks: `attempt_started(assignment,
attempt)`, `attempt_succeeded(assignment, attempt, result)`,
`attempt_failed(assignment, attempt, error, usage)`, and
`attempt_deferred(assignment, attempt)`. The runs package uses these hooks
for durable attempt accounting; applications using only an online pool must
provide their own durable storage if they want crash recovery.

## Provider and format extensions

Provider identity is an instance-owned `ProviderRegistry`. The maintained
`openai`, `azure_openai`, `anthropic` and `system_one`
adapters register from `lmpool-providers`. An installed package can register a
`ProviderAdapter` under the `lmpool.providers` entry-point group. Its
version-2 descriptor declares `ProviderCapabilities` and a `backend_factory`; discovery
does not construct provider clients. A completion backend implements
`lmpool.backends.base.Backend.complete(ProviderCall) -> BackendResult`.

Adapters that support connection profiles also declare a `ConnectionDescriptor`:
pure defaults from an explicit environment, a versioned settings identity, typed
supported option names, and a lazy `backend_factory(ConnectionBinding)`.
Core owns immutable `ConnectionBinding` and `SecretRef`; optional adapters own
their endpoint/account normalization and client construction. A provider without
a connection descriptor rejects selected profiles. The OpenAI/Azure/Anthropic adapters
and the System One adapter implement this contract.

Binding identity determines backend sharing; model-name mappings determine
dispatch. Quota identity uses canonical provider/account/endpoint and deployment
or quota group, excluding profile aliases, credential references and transport
timeout. Every field added to a descriptor must be captured/validated before use.
Credential values resolve only inside lazy runtime client construction. SDK
factories must use captured non-secret settings and suppress ambient endpoint,
scope, API-version or auth-mode fallback. The Azure API-key client isolates the
SDK token-selection hook; a local HTTP test verifies API-key headers despite an
ambient AD token. Injected clients/backends remain borrowed. Direct runtime
models using injected backends need explicit binding metadata to describe
multiple accounts; their connection cannot be inferred from SDK defaults.

`RunService(provider_registry=...)` and the configuration loaders accept explicit
instance-owned registries. To replace a profiled adapter in a test, replace its
connection descriptor's factory as well as its unprofiled factory. No discovery
or schema operation may construct clients.
Batch-capable backends also implement `lmpool.batch.protocol.BatchBackend`,
including `encode_request_line` so byte limits use the provider's exact wire
format. A model's `provider_options` reach the backend as
`ProviderCall.provider_options`; an adapter that supports any must set
`model_validator`, which the pool calls at construction for each of its
models and which raises on anything the backend would not honor (including
configuration an option requires, such as cache-write prices). Without it,
any non-empty option set fails with `ProviderCapabilityError`. A provider that bills a failed call
should attach the billed `Usage` to the raised `BackendError` (`usage=`) or to
a batch `BatchProviderError`, so totals include the spend. `Usage.input_tokens`
counts the whole prompt; report prompt-cache reads in `cached_input_tokens` and
writes in `cache_write_input_tokens` so each is priced at its own rate. The
[LLM simulator](../../lmpool-llm-simulator/README.md) shows complete
adapters; its [manifest](../../lmpool-llm-simulator/pyproject.toml) declares their
entry points.

| Extension | Contract and registration |
|---|---|
| Token estimation | `TokenEstimator` in `lmpool.planning.estimator`; entry point `lmpool.tokenizers` |
| Content splitting | `ContentSplitter` in `lmpool.splitting`; entry point `lmpool.splitters` |
| Cost forecast | `CostForecastProvider` passed as `forecast_provider=` to a pool |
| Structured output | `StructuredOutputSpec` or a supported response-format type on `CompletionRequest` |
| Tracing | `JobTraceRecorder` passed as `trace_recorder=`, or `trace_config` in pool YAML |

Splitting permission is `CompletionRequest.splittable` or `Part.splittable`;
part metadata `split` selects text, Markdown, JSONL, CSV, or a registered
splitter. JSONL and CSV keep records whole. Trace files omit prompt
content unless `trace_config: {root: lmp-jobs, capture_content: true}` opts in.

### Decision provider extensions

A decision adapter declares
`ProviderCapabilities(online_completion=False, decisions=True)` and supplies
a factory returning a `DecisionBackend` from `lmpool.decision`. Its async
`decide(DecisionCall) -> DecisionResult` method answers the complete set of
named questions. No completion method is required for a decision-only
adapter. A provider serving both operations declares both capabilities and
implements both protocols. Declaring `decisions=True` with a factory result
that lacks the decision protocol fails during pool construction.

`DecisionCall` contains a state string plus `BooleanQuestion`, `ChoiceQuestion`,
and `ScoreQuestion` values. On every attempt the pool sets `DecisionCall.model`
to the selected candidate's configured `model`, so one discovered backend shared
by several pool models must send that identifier to the provider; callers of
`pool.decide` leave it unset. A backend bound to one model should reject a
different dispatched model structurally rather than answer as another. Return matching `BooleanAnswer`, `ChoiceAnswer`,
and `ScoreAnswer` values keyed by question id. Preserve actual provider model
identity, normalized `Usage`, and unknown response fields in `raw_metadata`.
Raise `BackendError(classification=...)` on provider errors. Disable SDK
retries so one backend invocation represents one pool attempt. The pool
validates question coverage and answer types and calculates cost using the
configured model prices.

Register the adapter under the same `lmpool.providers` entry-point group, or
pass a `ProviderRegistry` to `build_pool`. For application-owned backends,
use `decision_backends={"pool-model-name": backend}` (or a provider key) with
`OnlinePool`, `build_pool`, or `load_pool`. Injected backends are borrowed;
provider-created backends are owned and closed by the pool. Add `aclose()`
to an adapter backend that owns a client.

`lmpool.contracts.SupportsDecisions` is the small application-facing protocol
for `pool.decide(call, timeout_seconds=..., max_attempts=...)`. Decisions
reuse health and capacity reservations but bypass completion planning and
splitting; candidate ordering is descending quality, then name. The
[System One adapter](../../lmpool-providers/src/lmpool_providers/system_one/plugin.py)
shows a decision-only registration. Its
[user guide](../../lmpool-providers/docs/system_one.md) covers TypeSafe/Jev and
Microsoft Decision through configurable HTTP endpoints and authentication.
Runs currently has no durable decision job compiler.

## Testing integrations

For integration tests, inject a `MockBackend` or custom backend and a
`CharacterTokenEstimator`; no provider credentials are needed. See the
[public development checks](../../../.process/DEVELOPMENT.md#repository-development).
