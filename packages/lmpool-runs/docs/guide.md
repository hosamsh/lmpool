# `lmpool-runs` user guide

[Guide index](../../../README.md) · [Setup](../../../.process/SETUP.md) · [Glossary](../../../.process/SETUP.md#terms)

Contents: [1. Install and declare a job](#1-install-and-declare-a-job) · [2. Validate, submit, and work](#2-validate-submit-and-work) · [3. Inspect and control the lifecycle](#3-inspect-and-control-the-lifecycle) · [4. Submit from Python](#4-submit-from-python) · [5. Compose larger jobs and plugins](#5-compose-larger-jobs-and-plugins) · [6. Local calibration jobs and coherent evidence](#6-local-calibration-jobs-and-coherent-evidence) · [7. Preview workspace configuration](#7-preview-workspace-configuration) · [8. Configure the host runtime](#8-configure-the-host-runtime) · [Troubleshooting and next steps](#troubleshooting-and-next-steps)

`lmpool-runs` turns a reusable **job** definition into a durable **run**.
It owns the `lmpool` lifecycle handlers, compiler plugins, source resolution, SQLite state,
workers, recovery, and export. It composes online and batch pools.

## 1. Install and declare a job

```bash
uv add lmpool-runs "lmpool-providers[openai]"
export OPENAI_API_KEY=...  # or put it in .env for the CLI
```

Use the online `pool.yaml` from the [lmpool guide](../../lmpool/docs/guide.md). Save this
`job.yaml` beside it:

<!-- doc-test: job=job.yaml -->
```yaml
name: short-summary
kind: completion
pool: pool.yaml
state:
  backend: sqlite
  path: .lmpool/runs.db
job:
  messages:
  - role: system
    content: Summarize each input in one sentence.
  parts:
  - id: first
    content: A short document to summarize.
  request:
    max_output_tokens: 100
```

Job-relative source and pool paths are resolved at submission. The default
state path is `.lmpool/runs.db` beside the job when neither `state.path` nor
workspace `runtime.state.path` is set. `run --state PATH` overrides both. The CLI
loads `.env` in the current directory; shell exports take precedence. For reusable
defaults and named pools, follow [Create and use a workspace](configuration.md#create-and-use-a-workspace).

## 2. Validate, submit, and work

<!-- doc-test: cli -->
```bash
uv run lmpool validate job.yaml       # parse and compile; no provider call
uv run lmpool plan job.yaml           # fit and cost preview; no run created
uv run lmpool run job.yaml --index .lmpool/run-index.db  # prints Run created: <run-id>
uv run lmpool worker --state .lmpool/runs.db --index .lmpool/run-index.db --once
uv run lmpool status RUN_ID --state .lmpool/runs.db --index .lmpool/run-index.db --json
uv run lmpool result RUN_ID --state .lmpool/runs.db --index .lmpool/run-index.db
```

Replace `RUN_ID` with the ID printed by `run`. These commands run beside the
saved YAML files. Validation/planning are local; the worker makes live provider
calls. A single sweep is not a completion guarantee. Run
`uv run lmpool worker --state .lmpool/runs.db` as a continuing worker.
The run record atomically captures an all-inline workload envelope and the
pool revision. Recovery uses those recorded values; original files remain
provenance. Accepted outputs are checkpointed. Online calls in flight at a
crash may repeat; provider batches reattach from stored snapshots.

Online jobs dispatch a bounded wave of parts by default, using the sum of
their model parallel request limits. Remaining parts wait before entering
per-call capacity waits. Standalone completion jobs can set a top-level
`execution: {max_parallel_parts: 4}` to choose an explicit bound.

Representative result fields:

```json
{"status": "succeeded", "items": {"first": "A short summary."}, "failures": []}
```

Model text varies. Inspect `items` for accepted part outputs and `failures` for
unsuccessful work; partial outcomes keep both. A missing or excluded part has
no invented output. See [status-to-action guidance](cli.md#6-troubleshooting-and-recovery).

## 3. Inspect and control the lifecycle

| Need | CLI command |
|---|---|
| Counts and details | `progress`, `parts`, `work-units`, `attempts`, `failures`, `revisions` `RUN_ID` |
| Follow or export | `watch RUN_ID`, `export RUN_ID --out runs.json` |
| Recover pending work after a crash | Restart `worker` against the same state/index; pending batches reattach |
| Retry failed/unfinished settled work | `resume RUN_ID` creates a failed-work generation; rejects live batches |
| Start a new generation | `rerun RUN_ID --failed`, `--all`, or `--parts first` |
| Change pool on rerun | `rerun RUN_ID --failed --pool replacement.yaml` |
| Request cancellation | `cancel RUN_ID` (worker settles provider work) |
| Generate schemas | `schema job`, `schema pool` |

`result RUN_ID --format jsonl` exports one item per line. Run-index location
can be set with `--index` or `LMPOOL_RUN_INDEX`; a `--state` path opens a
specific SQLite database. The [CLI reference](../../lmpool/docs/cli.md) documents all
flags and status semantics.

Crash recovery retains committed online checkpoints and reconstructs pending
work from captured inputs, even after the original files are deleted. A dead
worker's lease must expire before another worker can claim its run.

Recovery verifies accepted online checkpoints against their successful attempt
and recorded pool revision. Configured aliases and actual provider deployments
remain distinct. A pool replacement can change prices or retire an alias;
accepted work retains its original cost, while newly dispatched work uses the
new revision. Missing or inconsistent checkpoint evidence fails explicitly
before dispatch. Cancellation during lease acquisition waits for the outstanding
claim/read to settle, then releases only that worker's lease.

Online provider execution and local acceptance have separate commit boundaries.
If a provider completed but no checkpoint committed, recovery can resend that
work. The generic online backend contract provides no idempotency key or remote
reattachment guarantee. Attempts with `process_lost_in_flight` and `retried` have
an unknown provider outcome, usage and cost; their recorded zeros do not prove
zero spend. Run totals include known recorded spend. If usage committed before
acceptance was interrupted, that spend remains recorded even when a retry adds
another charge. A late result from a worker that lost its lease records known
spend on its original attempt without replacing accepted output.

## 4. Submit from Python

Programmatic work carries a typed pool configuration so another worker can
rebuild the pool:

Save `durable.py` beside `pool.yaml`, then run `uv run python durable.py`.
This complete script submits and executes live work in one process.

<!-- doc-test: script=durable.py -->
```python
import asyncio
import json
import sys
from lmpool import Message, RequestOptions
from lmpool.config import load_pool_config
from lmpool_runs import CompletionJobSpec, RunService

async def main():
    spec = CompletionJobSpec(
        pool_config=load_pool_config("pool.yaml"),
        messages=(Message.user("Summarize durable execution."),),
        parts=(),
        request_options=RequestOptions(max_output_tokens=100),
    )
    async with RunService.sqlite(".lmpool/runs.db") as service:
        accepted = await service.submit(spec)
        await service.advance(accepted.run_id)
        view = await service.status(accepted.run_id)
        result = await service.result(accepted.run_id)
        sys.stdout.write(json.dumps({"run_id": accepted.run_id, "status": view.status,
                                    "items": dict(result.items)}) + "\n")
        return result

if __name__ == "__main__":
    result = asyncio.run(main())
```

For declarative jobs, `load_job_spec("job.yaml")`, then
`await service.preview(spec)` or `await service.submit(spec)`. Service methods
also expose progress, attempts, revisions, domain projections, resume, rerun,
cancel, and `work_once()`. `IndexedRunWorker` processes an index of run
databases. `export_run_documents` supports Python-side export.

Run databases intentionally retain inline prompts and source content for
recovery, plus accepted outputs and attempt diagnostics. Evidence snapshots
include captured inputs; operational exports include accepted outputs and
attempt/failure details. Trace content settings do not remove this durable
evidence. Treat databases, snapshots and exports as workload data when sharing
or retaining them. Keep authentication in backend/environment configuration;
unknown job/pool extension fields are preserved and are not a secret store.

## 5. Compose larger jobs and plugins

Completion parts can be inline, files, folders, or ZIP inputs, with optional
splitting and a response schema. Referenced source files, schema files, folders
and archives must stay inside the canonical job directory, including absolute
paths and symlink targets. Folder members must also stay inside their selected
folder; include patterns are relative globs without parent or dot components.
Links inside the allowed root are supported; escaping, broken, cyclic or
concurrently replaced links fail before run acceptance or provider calls.

ZIP inputs are read in memory without extraction. Member names must be
canonical relative POSIX paths: absolute/drive paths, backslashes, NULs,
dot/parent/empty components, duplicates, file/directory aliases and symlink
entries are rejected across the entire archive before any member payload is
read. Typed source limits bound the container, member/decompressed bytes,
discovery and aggregate text; see the [source-limit defaults](../README.md).
There is no separate compression-ratio limit.
Confined reads require OS support for descriptor-relative no-follow opens;
unsupported platforms raise an explicit source error. Top-level job, pool and
state paths are application-selected paths, with shared pool configurations
permitted outside the job directory.

To ask several judges to review the same
input and then consolidate their answers, save `panel.yaml` beside `pool.yaml`:

<!-- doc-test: job=panel.yaml -->
```yaml
name: review-panel
kind: panel
pool: pool.yaml
job:
  task: Review this proposal for risks.
  input: A service will store user uploads for 30 days.
  judges:
    - {id: security, role: Security reviewer}
    - {id: operations, role: Operations reviewer}
    - {id: final, role: Final decision}
  consolidation: {enabled: true, judge: final, minimum_successful_raters: 2}
```

The `security` and `operations` judges can run independently; `final` waits
for both. To run separate jobs in dependency order, save `graph.yaml` beside
the same pool:

<!-- doc-test: job=graph.yaml -->
```yaml
name: review-graph
kind: graph
jobs:
  draft:
    kind: completion
    pool: pool.yaml
    job:
      messages: [{role: user, content: Draft a release summary.}]
  review:
    kind: completion
    pool: pool.yaml
    needs: [draft]
    job:
      messages: [{role: user, content: Review the release summary.}]
```

`review` waits for `draft` and receives its accepted output. With no explicit
`inputs`, built-in completion nodes append a user message beginning
`Materialized upstream outputs:` followed by a JSON mapping of dependency names
to their outputs. Thus the review request includes both its own instruction and
the generated draft. For a built-in node, an explicit binding such as
`inputs: {summary: {from: draft.result}}` selects the value under that name;
it is included in the same appended message. Bindings may select nested fields
of structured outputs, using zero-based decimal indexes for arrays. A node with
explicit parts returns a map keyed by part ID. Select the part before its JSON
fields: `draft.result.part-a.records.0.label`. Annotation nodes use batch part
IDs, for example `annotate.result.batch-000001.records.0.annotations.label`.
There is no implicit flattening across batches: `annotate.result.records` does
not select all annotated records. Selecting `annotate.result` returns the whole
part map, and selecting `annotate.result.batch-000001` returns that part's raw
content string. JSON strings are decoded only while following further path
segments; stored outputs and their revision/hash evidence are preserved.
Paths use dot-separated keys without an escaping syntax; for a key containing
a dot, bind its enclosing object instead.

Optional compilers use their declared typed ports instead: for example,
adjudication's `inputs.generation` requires a complete generated-candidate result,
and calibration's `inputs.judging` requires full ballot evidence. Merely naming
`needs` does not satisfy those plugin contracts. See the [glossary](../../../.process/SETUP.md#terms)
for panel jobs versus judge panels, and parts versus work units/attempts. Validate
either file with `uv run lmpool validate panel.yaml` or
`uv run lmpool validate graph.yaml`, then submit it with `run` and start a
worker as in section 2. Inspect `judges RUN_ID` or `graph RUN_ID` for the
corresponding projection.

A real batch may remain pending after its first worker pass; repeat `worker`
until it settles.

`kind: annotation` arrives by installing
[lmpool-annotation with runs](../../lmpool-annotation/docs/runs.md). Durable custom compilers
register under `lmpool.job_compilers` and declare a `CompilerIdentity`;
restoration fails explicitly when the recorded identity is unavailable or
changes. The [developer guide](integration.md) covers compiler
contracts.

## 6. Local calibration jobs and coherent evidence

Install [lmpool-calibration with runs](../../lmpool-calibration/docs/runs.md)
for `judge_calibration_evaluation` and `judge_calibration_apply`. These use the
same submit/worker/result lifecycle and require online pool configurations, but
their accepted local outputs perform no provider work and incur zero provider
cost. Evaluation captures a benchmark, ballots and an optional expected manifest;
without expected slots its coverage remains unknown. Application requires the
fitted artifact and an independent `job.context` for the new scores/distributions.
Compatibility is validated during local acceptance.

In graphs, the evaluation `judging` port captures an upstream judging child's
full ballots, expected slots and exclusions. That child may use online or batch
execution. The application `inputs` port instead expects context plus declared
scores/distributions. Both local kinds restore from captured inline inputs after
source deletion. See the plugin guide for complete job files and an executable
walkthrough.

Use `await service.evidence_snapshot(run_id)` for one coherent public read of
captured inputs/compiler identity, output revisions/hashes, accepted actual unit
identities, ballots, exclusions and child links. For a judging graph, read the
judge child ID from `graph_node_runs`. The optional plugin's
`calibration_evidence_bundle(snapshot, benchmark)` binds that snapshot to a
benchmark. Separate `parts`, `work_units` and `ballots` calls can observe different
moments; the operational `lmpool export` command does not replace this calibration
bundle.

## 7. Preview workspace configuration

`lmpool config` resolves a workspace YAML/env surface for inspection. It reports
effective pool fields, request policy, failure/resume defaults and their origins.
`validate JOB`, `plan JOB` and `run JOB` consume the same configuration and accept
`--config`. The selector is an explicit flag, then `LMPOOL_CONFIG`, then
`lmpool.yaml` in the invocation directory; there is no parent/home search.

For example, save this as `lmpool.yaml` beside an existing annotation job:

```yaml
schema_version: 1
pool_defaults:
  common:
    tokenization: {kind: heuristic, chars_per_token: 4}
  kinds:
    online:
      retry: {max_attempts: 2}
job_defaults:
  common:
    failure: {max_attempts_per_unit: 2, continue_independent_work: true}
  kinds:
    annotation:
      job:
        request: {max_output_tokens: 1024}
```

```bash
uv run lmpool config schema
uv run lmpool config validate --config lmpool.yaml --strict
uv run lmpool config resolve --config lmpool.yaml --job annotation-job.yaml
uv run lmpool validate annotation-job.yaml --config lmpool.yaml
uv run lmpool plan annotation-job.yaml --config lmpool.yaml
uv run lmpool run annotation-job.yaml --config lmpool.yaml
```

Request precedence is pool defaults → selected pool `request_defaults` → common
job defaults → compiler-kind defaults → graph defaults → explicit `job.request`.
Typed `CompletionJobSpec.request_options` supplies that final explicit layer.
Within workspace scopes, registered `LMPOOL__...` env leaves
override YAML. An explicit job value still wins. For example,
`LMPOOL__JOB_DEFAULTS__KINDS__ANNOTATION__JOB__REQUEST__MAX_OUTPUT_TOKENS=2048`
changes the annotation default, while an explicit job cap of 4096 still wins.
Null clears an inherited cap to the compiler's fallback. False, zero temperature
and empty model-name sequences retain their meanings; metadata and sequences
replace, while declared preference leaves merge.

Supported fields come from installed compiler descriptors. Completion,
annotation, adjudication, tournament, candidate generation and panel jobs
support `max_output_tokens`, `temperature` and `preferences` under `job.request`;
batch execution rejects active streaming and request deadlines. Replaced flat
controls are rejected. Completion's `response_schema` stays an explicit
compiler-owned job field; annotation and judging generate their response schemas.
Use kind-specific defaults for `job.reduction`, annotation `job.batching`,
`job.validation`, `job.prompt` and `job.sequencing`, and other declared domain
fields. See the [option reference](../../../.process/SETUP.md#configuration-reference).
Unsupported active defaults fail. Inactive/unknown data stays immutable and is
reported with redacted values; strict inspection checks inactive registered
sections and fails on unconsumed extensions. Online retry/breaker defaults belong
under `pool_defaults.kinds.online`; batch defaults never inherit them. Pool kind
and models must come from the selected pool.

Job commands accept `pool: {profile: name}` when `pools.name` is a full pool in the
workspace. A normal `pool: ./pool.yaml` remains supported. Models can select a
provider connection with `connection_profile`. Host runtime settings are described below.
Graph inspection resolves each node without reading workload sources. Graph-kind
and explicit parent `job.request` defaults apply below explicit node settings;
each node validates inherited fields against its compiler capabilities. Workload sources,
compiler semantics, capacity planning and provider options are outside this
preview's validation scope. Metadata, opaque options and unknown values remain
redacted even in displaced origins. The inspection fingerprint excludes their
values and must not be used as a durable run identity.

Submission captures full effective request/failure/resume values and their owner
identities and provider bindings in workload-envelope version 3. Completion and
annotation compiler contracts are version 3, graph is version 2, and request
policy is version 2. Original files are provenance;
recovery never reads them or expands captured strings again. All graph-node pool
and request settings freeze when the parent is accepted, including nodes whose
upstream result data arrives later. Unsupported inherited controls fail before
run creation. A rerun without a replacement pool uses its recorded revision;
replacement pools cannot redefine the immutable job's request defaults.

For completion/annotation, a cleared output cap derives `min(1024, model max)`
per model consistently in capacity checks, planning and provider dispatch.
Direct core/batch pools also consume `PoolConfig.request_defaults`, preserving
omitted, explicit null and falsy request values. They do not load workspace
defaults automatically; use a resolved typed pool or put defaults in the pool
file. [Direct Python configuration](../../lmpool/docs/guide.md#4-configure-execution-and-extend-providers)
shows the same behavior without runs.

Provider connections belong in the workspace's `providers` mapping. For example:

```yaml
providers:
  primary:
    provider: openai
    endpoint: ${OPENAI_BASE_URL:-https://api.openai.com/v1}
    account: team-primary
    credential: {env: TEAM_OPENAI_KEY}
    timeout_seconds: 30
```

Add `connection_profile: primary` to the existing pool model whose `provider`
is `openai`. The profile provider must match. Profile labels are provenance;
equivalent bindings share a backend, and account/endpoint/deployment identity
determines quota sharing across pools on one `PoolRuntime`. Different credential
references or transport timeouts select distinct backend instances while sharing
quota for the same account/deployment. Credential values never enter snapshots
or inspection fingerprints. Keys may rotate behind the recorded env reference.

Batch aliases share `max_active_batches` admission within one batch operation.
Independent batch operations and processes do not share a global batch quota
coordinator. Online and decision RPM/TPM sharing requires the same `PoolRuntime`.

OpenAI and Anthropic profiles require a declared non-secret `account` identifier.
Azure OpenAI derives it from the resource endpoint; System One derives it from
the endpoint origin for TypeSafe/Jev, Microsoft Decision and other compatible APIs.
OpenAI supports string `options.organization` and `options.project`; Azure OpenAI
supports a non-null `api_version`, resolved from its environment/default if
omitted. Unknown active settings, raw credentials, and endpoint
URLs containing user credentials, queries or fragments fail before acceptance.
Profile transport timeouts must be finite positive numbers; defaults are 600s
for OpenAI, Azure OpenAI and Anthropic, and 60s for System One. They are separate from job request
deadlines and do not determine quota identity.

`LMPOOL__PROVIDERS__PRIMARY__TIMEOUT_SECONDS=15` overrides that workspace profile's
timeout. Registered scalar leaves also include endpoint, account and credential
env-reference names. Explicit `${VAR}` references expand once; credential values
must use `credential: {env: NAME}`, never `${KEY}`. Strict validation checks
inactive profiles too, without resolving credentials or constructing clients.

Unprofiled models use their implemented adapter defaults at acceptance. OpenAI
captures `OPENAI_BASE_URL`, organization/project scope and its key reference;
Anthropic captures `ANTHROPIC_BASE_URL` and the selected `ANTHR_API_KEY` or
`ANTHROPIC_API_KEY` reference. Azure captures `AZURE_OPENAI_ENDPOINT` and
`AZURE_OPENAI_API_VERSION`. System One captures `SYSTEM_ONE_ENDPOINT` and
`SYSTEM_ONE_AUTH`, defaulting to the TypeSafe/Jev endpoint and Bearer authentication,
and a credential reference to `SYSTEM_ONE_API_KEY`. Use explicit
[System One profiles](../../lmpool-providers/docs/system_one.md#connections) for
multiple endpoints, authentication modes or accounts; each profile can reference
its own credential environment variable. Azure resource endpoints must be available
when resolving connections. Unprofiled OpenAI/Anthropic connections use one
implicit default account namespace; use explicit profiles to describe multiple
accounts. Scripted providers do not expose connection profiles.

Python can resolve an individual connection without files, clients or credentials:

<!-- doc-test: run -->
```python
from lmpool.connections import resolve_connection_profile
from lmpool.providers import discovered_providers

binding = resolve_connection_profile(
    {"provider": "openai", "account": "team-primary", "credential": {"env": "TEAM_OPENAI_KEY"}},
    registry=discovered_providers(), env={}, profile_name="primary",
)
assert binding.endpoint == "https://api.openai.com/v1"
assert binding.credential.env == "TEAM_OPENAI_KEY"
```

For a typed pool use `resolve_pool_connections(config, registry=..., env=...,
profiles=...)` from `lmpool.config`, then build through the online or batch owner.
`RunService`, `load_configured_job` and `inspect_configuration` accept an explicit
`provider_registry` for application adapters. A typed `ModelSpec.connection`
binding is authoritative and never re-expands current defaults. Inject backends
by model name when bindings differ; a provider-wide injection would be ambiguous.
Direct runtime pools with unbound, injected backends use caller-owned connection
identity, so their SDK endpoint cannot be inferred automatically.

Provider adapter contracts are version 2 and configuration capture is version 3.
Envelope version 3 records connection bindings and rejects older envelopes;
there is no compatibility loader. Recovery uses recorded endpoint/account/schema
identities, including graph node revisions. An endpoint/account change requires
an explicit replacement pool revision. Host runtime values stay separate from that snapshot.

Python callers supply configuration, environment and a registry explicitly. This
example changes only pool policy and uses the built-in completion descriptor:

<!-- doc-test: python -->
```python
from pathlib import Path

from lmpool_runs import ApplicationConfig, CompilerRegistry, CompletionCompiler, resolve_configuration

base = Path("/application")
config = ApplicationConfig(
    {"pool_defaults": {"common": {"policy": {"allow_splitting": False}}}},
    base_path=base,
)
pool = {
    "kind": "online",
    "models": [{
        "name": "small", "provider": "openai", "model": "example",
        "limits": {"context_window": 32000, "max_output_tokens": 2048, "max_parallel_requests": 1},
        "pricing": {"input_per_1m": "1", "output_per_1m": "2"},
    }],
}
preview = resolve_configuration(
    config, env={}, registry=CompilerRegistry([CompletionCompiler()]),
    pool=pool, pool_base_path=base,
    job={"kind": "completion"}, job_base_path=base,
)
assert preview.pool.policy.allow_splitting is False
assert preview.request.to_config_dict() == {}
assert preview.inspection()["execution_ready"] is False
```

`load_application_config` requires an explicit absolute path and accepts
host-supplied `bootstrap_limits=DocumentLimits(...)`. `inspect_configuration`
adds bounded CLI-style file selection with explicit `cwd`, `env`, registry and
optional aggregate `read_budget`. It reads configuration documents only. Workspace
settings cannot enlarge their own bootstrap read budget. Python resolution never
loads dotenv files or changes the process environment.
`load_configured_job(path, env=..., registry=..., cwd=..., config_path=...)` applies
the CLI selector with explicit inputs. Alternatively pass an `ApplicationConfig`
and explicit `env` to `RunService`; an omitted application config uses built-in
defaults without file discovery. Typed pool/request inputs are already resolved
and never undergo environment interpolation again.
Host depth/node/string budgets also apply to Python inputs and after environment
expansion; repeated references are measured before assembling expanded strings.
Unknown/inactive sections and opaque metadata/options stay uninterpreted data.

## 8. Configure the host runtime

The same workspace can configure state/index paths, SQLite wait, worker leases,
worker/watch cadence and existing document/source budgets:

```yaml
runtime:
  state:
    path: .lmpool/runs.db
    index_path: .lmpool/run-index.db
  sqlite:
    busy_timeout_seconds: 5.0
  worker:
    poll_interval_seconds: 1.0
    lease:
      heartbeat_interval_seconds: 30.0
      retry_interval_seconds: 1.0
      max_failures: 3
      stale_after_seconds: 120.0
  watch:
    poll_interval_seconds: 1.0
  inputs:
    documents:
      max_bytes: 16777216
    sources:
      max_file_bytes: 16777216
```

The timing and input values retain built-in defaults; the two paths explicitly
select workspace-relative destinations. Omitting `runtime.state.path` keeps
the job-relative `.lmpool/runs.db` default; omitting `index_path` keeps
`LMPOOL_RUN_INDEX`, then the XDG/home index rule. Declared YAML paths resolve
against the workspace directory. An explicit job `state.path` overrides the
workspace destination. Invocation `--state`/`--index` paths resolve against cwd.

`--config` also applies to workers, watch, lifecycle queries and export. A worker
uses current host settings and captured workload settings. For example:

```bash
uv run lmpool worker --config lmpool.yaml --once
uv run lmpool watch RUN_ID --config lmpool.yaml --poll-interval 0.5
```

Resolution is built-ins, workspace, registered scalar environment leaves, then
explicit invocation arguments. `LMPOOL__RUNTIME__SQLITE__BUSY_TIMEOUT_SECONDS=0`
requests no SQLite lock wait; `LMPOOL__RUNTIME__WORKER__POLL_INTERVAL_SECONDS=2`
changes worker cadence. Worker and watch polling remain separate from provider
batch polling. Explicit `${VAR}` references expand once; env leaf values remain
literal after decoding. `config resolve` includes runtime values and a separate
`runtime_origins` map; `config validate` includes the runtime explanation too.

A configured state path selects that database for a worker; otherwise it
discovers the selected index's databases. Python runtime paths resolve against
the resolver's explicit `cwd`; workspace/env runtime paths use the workspace base.

Durations must be finite numbers, with booleans rejected. SQLite wait accepts
zero; polling/lease durations are positive. All source/document counts and
`max_failures` are positive integers. The lease requires
`stale > heartbeat + max_failures * sqlite_wait + (max_failures - 1) * retry`.
This configured margin does not bound host or event-loop stalls.

The first successful worker claim records its lease schedule transactionally.
Other claimants must match it, including after an expiry; a different schedule
requires a new state database. SQLite wait may vary when each worker still
satisfies the same lease margin. State/index connections and all services made
by one indexed worker receive that worker's configured SQLite policy.

Workspace files are initially read under bootstrap limits. Their resolved host
budgets then apply to new job/pool/source inputs, preview, submission and explicit
replacement pools. An explicitly supplied Python `bootstrap_limits` also caps
subsequent document budgets; any constrained field is explained in provenance.
The aggregate `DocumentReadBudget` remains a separate explicit host guard.
New input ceilings never reopen sources or impose new file-reading limits on an
accepted all-inline workload. Jobs cannot contain `runtime` settings.

Python callers use the same immutable owner and explicit resolver:

<!-- doc-test: run -->
```python
from pathlib import Path
from lmpool_runs import ApplicationConfig, resolve_runtime_configuration

base = Path.cwd()
host = resolve_runtime_configuration(
    ApplicationConfig({"runtime": {"sqlite": {"busy_timeout_seconds": 0}}}, base_path=base),
    env={}, cwd=base,
).config
assert host.sqlite.busy_timeout_seconds == 0
assert host.worker.lease.stale_after_seconds == 120
```

Pass `runtime_config=host` to `RunService.sqlite`, `RunRepository` and
`IndexedRunWorker`; pass `sqlite_config=host.sqlite` to `RunLocationRepository`.
`RunService.sqlite` constructs a matching repository before use. A borrowed
repository/index must already match the service's SQLite/lease policy. Explicit
`source_limits`/`document_limits` arguments override the corresponding runtime
budgets. `runtime=` still supplies the shared pool capacity ledger; it is separate
from host `runtime_config`. Python performs no implicit workspace discovery.

Run schema version 8 adds [attempt telemetry](configuration.md#reasoning-and-truncated-output). Earlier schemas fail with an
actionable error and are never migrated or rewritten. Workload envelope version 3
is unchanged. Host values are operational and do not enter workload semantic
fingerprints. Runtime export/quota/tabular defaults now have typed consumers;
trace settings retain pool `trace_config`. Forecast/responsiveness tuning remains
deferred. See [Unified configuration](../../../.process/SETUP.md#configuration) for the current
compiler/capture versions and complete owner/default reference.

## Troubleshooting and next steps

| Symptom | Inspect | Next action |
|---|---|---|
| Run remains pending/waiting | `status`, `parts` and `work-units` with the same state/index | Start/restart the worker; keep it running for deferred batches |
| `resume` conflicts with a live batch | `work-units` and the conflict message | Restart the worker against existing state; resume is a new failed-work generation after remote work settles |
| Restoration unavailable | Worker exception naming the recorded compiler identity | Install that compatible plugin; recovery uses captured inputs, not original source files |

See [recovery commands](cli.md#6-troubleshooting-and-recovery) for leases,
state paths and selective reruns. Changed source content needs a new submission.

[Guide index](../../../README.md) · [Next: durable annotation](../../lmpool-annotation/docs/runs.md)
