# Workspace, job and host configuration

Runs owns workspace selection, default layering, durable job policy and host settings. For the relationship between pool, job and workspace files, see the [shared overview](../../../.process/SETUP.md#configuration).

## Create and use a workspace

In an application created with `uv init`, run `uv add lmpool-runs`. In this
checkout use `uv sync` instead. Save the following as `lmpool.yaml`; its limits
and prices are illustrative, so replace them with your deployment's values
before live execution. This example keeps the pool inside the workspace; a
separate [online pool file](../../lmpool/docs/guide.md#1-install-and-configure-a-pool)
is equally supported.

<!-- doc-test: file=lmpool.yaml -->
```yaml
schema_version: 1
runtime:
  state:
    path: .lmpool/runs.db
    index_path: .lmpool/run-index.db
providers:
  primary:
    provider: openai
    account: example-team
    credential: {env: OPENAI_API_KEY}
    timeout_seconds: 60
pool_defaults:
  common:
    planning: {max_reduce_levels: 2}
    tokenization: {kind: heuristic, chars_per_token: 4}
  kinds:
    online:
      execution: {capacity_wait_timeout_seconds: 60}
      request_defaults:
        max_output_tokens: 256
        preferences: {timeout_seconds: 30}
pools:
  standard:
    kind: online
    models:
      - name: primary
        provider: openai
        model: gpt-4o-mini
        connection_profile: primary
        limits: {context_window: 128000, max_output_tokens: 16384, max_parallel_requests: 2}
        pricing: {input_per_1m: 0.15, output_per_1m: 0.60}
job_defaults:
  kinds:
    completion:
      job:
        request: {max_output_tokens: 100}
```

Save `job.yaml` beside it:

<!-- doc-test: job=job.yaml -->
```yaml
name: configuration-example
kind: completion
pool: {profile: standard}
job:
  messages:
    - {role: user, content: Explain what a reusable configuration does in one sentence.}
```

`pool: {profile: standard}` selects `pools.standard`. To use a separate file,
replace that selector with `pool: pool.yaml`; the same workspace defaults apply.
A pool profile is a complete pool definition. A provider profile describes a
connection selected by a model's `connection_profile`.

Check the files from their directory:

```bash
uv run lmpool config validate --config lmpool.yaml --strict
uv run lmpool config resolve --config lmpool.yaml --job job.yaml
uv run lmpool validate job.yaml --config lmpool.yaml
uv run lmpool plan job.yaml --config lmpool.yaml
```

These checks make no provider calls. The resolved cap is 100 tokens from the
completion default; the per-attempt timeout is 30 seconds from the pool default.
The provider connection's 60-second transport timeout is a separate setting.
To execute live work, export `OPENAI_API_KEY` or set it in the current
directory's `.env`, then run:

```bash
uv run lmpool run job.yaml --config lmpool.yaml
uv run lmpool worker --config lmpool.yaml
# In another terminal, replace RUN_ID with the id printed by run:
uv run lmpool result RUN_ID --config lmpool.yaml
```

Select a workspace with `--config PATH`, `LMPOOL_CONFIG`, or `./lmpool.yaml`.
There is no parent-directory search. Explicitly selected missing files fail.
With no selected or conventional file, built-in defaults apply. Relative pool
paths use the job directory; workspace paths, including runtime state/index and
trace roots in defaults, use the workspace directory. CLI `--state`/`--index`
paths use the invocation directory. Workload sources must remain inside the job's
allowed source root; pool files may be outside it. The CLI loads `.env` from the
invocation directory, and shell exports win. See [setup](../../../.process/SETUP.md).

Python uses explicit inputs rather than implicit workspace discovery:

```python
import os
from pathlib import Path
from lmpool_runs import load_configured_job
from lmpool_runs.compilers import default_compiler_registry

registry = default_compiler_registry()
spec = load_configured_job(
    Path("job.yaml"), config_path=Path("lmpool.yaml"),
    env=dict(os.environ), cwd=Path.cwd(), registry=registry,
)
compiled = registry.compile(spec)
```

This compiles without executing. `load_job_spec` loads the job document without
workspace selection; use `load_configured_job` for the CLI's selection and
layering behavior. Typed submissions can instead pass `ApplicationConfig` and
an explicit environment to `RunService`. The [runs guide](guide.md#8-configure-the-host-runtime)
explains passing resolved host policy as `runtime_config=`.

## Precedence

Pool fields layer from owner defaults through common/kind defaults to the
selected pool. Requests layer from owner defaults through pool request defaults,
common/kind job defaults, supported graph defaults and explicit job values;
programmatic request overrides apply last. At each workspace scope, registered
environment leaves override that scope's YAML before higher scopes apply.
Explicit job values win over workspace environment defaults. For example,
`LMPOOL__JOB_DEFAULTS__KINDS__ANNOTATION__JOB__BATCHING__CAPACITY_FRACTION=0.8`
replaces that workspace leaf when the annotation plugin is installed. Use YAML
or Python for lists/objects. Numeric and boolean env values use JSON scalars
(`0`, `0.8`, `false`, `null` where permitted), not quoted strings. Environment
paths use uppercase names separated by double underscores; profile/kind names
are matched in lowercase. For example:

```bash
export LMPOOL_CONFIG=./lmpool.yaml
export LMPOOL__JOB_DEFAULTS__KINDS__COMPLETION__JOB__REQUEST__MAX_OUTPUT_TOKENS=200
export LMPOOL__RUNTIME__WORKER__POLL_INTERVAL_SECONDS=2
uv run lmpool config resolve --job job.yaml
```

`${VAR}` / `${VAR:-fallback}` in supported authored fields expand once before
validation; missing required variables fail. A decoded `LMPOOL__...` value is
literal and is not interpolated again. These overrides address defaults and
registered provider/helper/host leaves, rather than arbitrary job or pool fields.

`RequestOptions` distinguishes omission from `None`, `0`, `False` and empty lists.
Preferences and output expansion merge by field. Arrays replace. An output cap of `null`
clears an inherited cap to the owner's fallback: completion derives
`min(1024, model maximum)`, judging uses 512, and candidate generation 1024.
Positive authored caps must fit. Direct online/batch pools consume typed
`PoolConfig.request_defaults` with the same planning/dispatch precedence.

Completion supports the full shared request contract. Annotation, adjudication,
tournament, candidate generation and panel jobs support the cap, temperature,
reasoning effort, output expansion and preferences. They own their generated
response contracts. Batch rejects enabled expansion, active streaming and
request/first-chunk timeouts. Batch pool documents reject online
retry, circuit-breaker, capacity-wait and decision-default controls.

Completion uses `job.reduction.instructions`, optionally overridden per part;
`pool.planning.max_reduce_levels` controls depth. Planning reserves actual prompt
wrappers. Annotation uses `job.batching`, `job.validation`, `job.prompt` and
`job.sequencing`; generic concurrency is root `execution.max_parallel_parts`.
Batching caps cannot exceed public capacity after context is reserved.

## Inspection and ownership

```bash
uv run lmpool config list
uv run lmpool config schema
uv run lmpool config validate --config lmpool.yaml --strict
uv run lmpool config resolve --config lmpool.yaml --job job.yaml
```

These commands create no clients, runs or databases. The catalogue lists owner,
scope, defaults, domains, units and capture metadata from registered schemas.
Inspection redacts opaque metadata/extensions/provider options and reports
winning/displaced origins. Workload compilation and capacity planning belong to
`validate JOB` and `plan JOB`. Unknown fields survive parsing; executing unowned
operational fields fails. Explicit `metadata`/`extensions` mappings hold inert data.
Strict workspace validation also rejects nonempty top-level `extensions`, since
no runtime consumer owns that section.
Tracing keeps canonical pool `trace_config`, also supported in pool defaults.
A supplied live `PoolRuntime` is explicit caller policy; `runtime.quota.initial_fill`
governs runtimes created by runs.

## Choose configuration options

Use `config list` for the installed owners' complete setting catalogue,
`config schema` for the workspace schema, and `schema pool` / `schema job` for
standalone document schemas. Installing a compiler plugin adds its job kind,
supported defaults and schema to these commands. Put domain defaults under
`job_defaults.kinds.<kind>.job`; common defaults must work for every consuming
kind, including local jobs that accept no request options.

## Job settings

These paths are relative to the job document. Reusable `failure`/`resume` values
can also go in `job_defaults.common` or a kind's defaults. Execution controls
are explicit per-job settings; graph nodes reject them. Do not place them inside
the task's nested `job:` mapping or in workspace job defaults.

| Path | Default or constraint | Purpose |
|---|---|---|
| `state.path` | `.lmpool/runs.db` beside the job, unless runtime overrides it | SQLite destination; explicit job state wins over workspace state, and `run --state` wins over both |
| `failure.max_attempts_per_unit`, `.continue_independent_work` | `2`, `true` | Durable attempt/recovery policy; distinct from online pool retry and batch polling |
| `resume.enabled`, `.default` | `true`, `failed_and_unfinished` | Enable failed/unfinished-work generations; restart the worker to recover pending batches |
| `execution.max_parallel_parts` | Derived from pool slots for online work | Positive bound on logical-part dispatch |
| `execution.stop_after_accepted` | Omitted | Positive accepted-part target; only independent unsplittable standalone online work; local outputs do not count |
| `job.request` | [Shared request fields](../../lmpool/docs/configuration.md#pool-and-request-settings) | Request controls consumed by the compiler; generated annotation/judging response formats stay compiler-owned |
| `job.splittable`, `job.response_schema` | Completion: `false`, no schema | Explicit permission to split; an inline schema or confined schema-file path requests structured output |
| `job.reduction.instructions` | Built-in reduction prompt | Completion reduction guidance; a part's `reduction.instructions` can override it |

Annotation-specific settings belong to the [annotation compiler](../../lmpool-annotation/docs/runs.md#configuration-defaults); judging and calibration settings belong to their [adjudication](../../lmpool-adjudication/docs/runs.md) and [calibration](../../lmpool-calibration/docs/runs.md) plugins.

## Reasoning and truncated output

A reasoning model can spend its output budget before producing JSON.
Set `job.request.reasoning_effort` to override the pool default. See
[provider mapping](../../lmpool-providers/docs/configuration.md#reasoning-effort)
for deployment settings. This online example starts at 512 tokens and allows
two increases, first to 1024 and then to 2048.

```yaml
job:
  request:
    reasoning_effort: low
    max_output_tokens: 512
    output_token_expansion:
      enabled: true
      multiplier: 2
      max_tokens: 2048
      max_expansions: 2
```

Expansion defaults to off. A provider stop of `length` or `max_tokens` can
trigger a larger retry for invalid structured output, a rejected result,
missing text or an unstructured completion. Valid structured responses are
accepted. Chunks and intermediate reductions keep their planned caps.
Each increase must fit the deployment's output, context and token-rate limits.
Parts share the job's estimated cost limit, including billed failed attempts.
When no larger retry fits, the truncation fails. Batch jobs reject enabled
expansion. Set their output cap explicitly.

Inspect `RunRepository.attempt_details(run_id)` to compare
`requested_output_tokens`, `finish_reason`, `output_tokens` and
`reasoning_tokens` on failed and successful calls. Missing provider details
are null. Reasoning tokens are already part of billed output tokens.

## Host settings

These paths belong under workspace `runtime`, never in a job. CLI flags override
the matching destination/cadence/export default. `runtime_config=` passes these
typed values to Python services/workers; `runtime=` supplies a shared capacity
ledger. They have separate roles.

| Path below `runtime` | Default | Meaning |
|---|---|---|
| `state.path` | `null` | Keep job-relative state unless a workspace destination is selected |
| `state.index_path` | `null` | Fall back to `LMPOOL_RUN_INDEX`, then the XDG/home index location |
| `sqlite.busy_timeout_seconds` | `5` | Finite nonnegative SQLite lock wait |
| `worker.poll_interval_seconds`, `watch.poll_interval_seconds` | `1` each | Positive worker/view cadence; distinct from provider batch polling |
| `worker.lease` | Heartbeat `30`, retry `1`, failures `3`, stale `120` | Coordinated lease schedule; see the [host configuration walkthrough](guide.md#8-configure-the-host-runtime) before changing it |
| `quota.initial_fill` | `0.5` | Initial fraction of process-local quota buckets, in `[0,1]`; does not change account limits |
| `export.list_limit`, `.event_query_limit` | `100`, `500` | Default run/event query limits; positive integers, capped at `1000` / `5000` |
| `export.page_size`, `.events_limit` | `1000`, `2000` | Export pagination and retained event count; positive integers, capped at `1000` / `5000` |
| `inputs.documents` | 16 MiB, depth `64`, nodes `100000`, expanded strings 64 MiB, aliases `100`, JSONL records `10000` | Bounded structured-document reads and expansion |
| `inputs.sources` | File 16 MiB, folder total 64 MiB, resolver text 128 MiB | File/folder/ZIP source discovery and byte ceilings; see the [source-limit reference](../README.md) for all fields |
| `inputs.tabular.max_bytes`, `.max_records` | 16 MiB, `10000` | Separate delimited-text byte/logical-record limits |

Workers sharing a state database must use its recorded lease schedule. Changing
that schedule requires a new database; a slower worker poll interval does not.
Host input limits apply to new reads. Recovery continues from captured inline
content under its recorded semantic configuration.

## Registered helper settings

Core's neutral `ConfigurationDescriptor` identifies a helper's typed parser, schema and owner. Runs resolves explicitly registered helper settings; it does not make pure helpers load configuration implicitly. See [calibration registration](../../lmpool-calibration/docs/configuration.md#pure-helpers) for the complete example.

## Capture and existing data

Submission captures resolved inputs, policies, pool revisions and compiler
identities atomically. Recovery uses the all-inline envelope and never rereads
source/pool/workspace files. Credentials resolve from captured env references.
New admission limits govern new reads.

Run SQLite schema 8 and batch snapshot schema 3 retain attempt telemetry.
Older versions are rejected without rewriting the files. Request options use
contract 3. Configuration capture remains at contract 3.
Compiler contracts: completion 3, annotation 3, adjudication 4, tournament 2,
candidate generation 2, panel 2, graph 3, calibration evaluation 2. Graph contract
3 aligns nested input paths with multipart output maps and array indexes.
Old identities require their matching build. No automatic migration or deletion
is provided. Keep existing databases with their matching build; a fresh state
path is only for new runs.

Optional scoring, throughput tuning, forecasting, plotting, replay, standalone
helper autodiscovery and scripted-provider profiles remain deferred. Prepared-work
and shared control-plane ceilings stay unbounded until measurements justify
limits. The supported configuration surfaces and capture contracts are described
in this guide; deferred controls are not configuration options.
