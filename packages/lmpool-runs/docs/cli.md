# lmpool-runs CLI reference

Install `lmpool-runs` for job validation, planning, submission, workers and run
inspection through the `lmpool` command. These handlers use `RunService`;
see [Python integration](integration.md) and the [runs walkthrough](guide.md).
The [core dispatcher](../../lmpool/docs/cli.md) also routes installed
[calibration commands](../../lmpool-calibration/docs/cli.md).

Contents: [Setup](#1-setup) · [Lifecycle](#2-the-lifecycle-in-one-screen) · [Commands](#3-command-reference) · [Recipes](#4-common-recipes) · [Cheat sheet](#5-cheat-sheet) · [Recovery](#6-troubleshooting-and-recovery)

## 1. Setup

```bash
uv sync                          # workspace checkout
uv run lmpool --help             # or add lmpool-runs to your project
```

See [shared setup](../../../.process/SETUP.md) for installation and tokenizer/network
assumptions, and [provider setup](../../lmpool-providers/docs/setup.md) for credentials.
Run lifecycle commands load `.env` from the current directory at startup; shell
exports take precedence (pool YAML also interpolates `${VAR}` itself, fail-loud
on unset vars).

Behavior worth knowing:

- **Errors** print `ExceptionType: message` to stderr and exit with code `2`.
- **Run-id resolution:** every run command accepts `--state PATH` (explicit
  SQLite file) or `--index PATH` (run-index database). Workspace
  `runtime.state.path` / `index_path` also select destinations. Fallback index:
  `${LMPOOL_RUN_INDEX}` or `${XDG_STATE_HOME:-~/.local/state}/lmpool/run-index.db`.
- **Human vs JSON:** inspection commands render human-readable tables by
  default; `--json` (where offered) switches to pretty JSON. Commands without
  a human renderer always print JSON.
- Nothing here blocks on a worker: submit from one terminal, operate from
  any other.

Use [Create and use a workspace](configuration.md#create-and-use-a-workspace)
for complete workspace/job files and the [configuration option reference](configuration.md#choose-configuration-options)
for defaults and supported scopes. Job, worker, lifecycle and export commands
accept `--config PATH`; it selects the same workspace for each invocation.

---

## 2. The lifecycle in one screen

For a complete first run, create `pool.yaml` and `job.yaml` from the
[runs walkthrough](guide.md#1-install-and-declare-a-job). The `jobs/contract-review.yaml`
paths below illustrate commands for your own job; that file is not supplied.
Validation/planning make no provider calls. A provider-backed worker makes live
calls. Local calibration jobs execute without providers.

```bash
uv run lmpool validate jobs/contract-review.yaml   # parse + compile, no spend
uv run lmpool plan     jobs/contract-review.yaml   # dry-run preview
uv run lmpool run      jobs/contract-review.yaml   # durable submit
# → Run created: 01K0A7ZJNP8R3P2F6KM5A4DBYQ

uv run lmpool worker                               # advance runs (leave running)

uv run lmpool status 01K0A7ZJNP8R3P2F6KM5A4DBYQ
uv run lmpool watch  01K0A7ZJNP8R3P2F6KM5A4DBYQ
uv run lmpool result 01K0A7ZJNP8R3P2F6KM5A4DBYQ
```

---

## 3. Command reference

### 3.1 `validate JOB` — check a job file

Parses the YAML, runs env interpolation, compiles the job (including the
pool config when `pool:` is set) and prints `Valid: <name> (<kind>)`.
Success establishes parsing and compilation; it does not establish request fit,
working credentials, remote availability, or output acceptance.

| Check | What success establishes | Still checked later |
|---|---|---|
| `validate` | Configuration parsing and job compilation | Planning, credentials, remote availability, acceptance |
| `plan` | Capability and request fit for the work previewed | Remote execution and output acceptance; graph children plan when executed |
| Worker | Provider execution or local computation, followed by acceptance | Only accepted outputs are usable results |

For example, a valid job requesting 100 output tokens against a model with a
32-token context can fail at `plan` with `RequestTooLargeError`.
Neither validation nor planning submits provider work.

```bash
uv run lmpool validate jobs/contract-review.yaml
```

### 3.2 `plan JOB` — preview without creating a run

Compiles the job, loads the pool, and prints the pool's explanation: parts
discovered, which will split and into how many chunks, eligible/rejected
models with reason codes, tokenization basis, and cold/warm/expected cost.

```bash
uv run lmpool plan jobs/contract-review.yaml
```

Jobs with a top-level pool print a capacity preview. Graph jobs use per-node
pools and currently print the job name and node count; `validate` still
loads and compiles each node's pool and job. No run state is created and
nothing is billed.

### 3.3 `run JOB [--state PATH] [--index PATH]` — submit durably

Compiles the job, records the run transactionally in the job's declared
`state.path`, registers it in the run index, and prints the run id.
Submission returns immediately — execution is the worker's job.

```bash
uv run lmpool run jobs/contract-review.yaml
# Run created: 01K0A7ZJNP8R3P2F6KM5A4DBYQ
```

State precedence is `--state`, explicit job `state.path`, workspace
`runtime.state.path`, then `.lmpool/runs.db` beside the job. Index precedence
is `--index`, workspace `runtime.state.index_path`, `LMPOOL_RUN_INDEX`, then the
XDG/home default. Invocation paths use cwd; authored paths use their declaring
file's directory. Submitting the same file twice creates two independent runs.

### 3.4 `status RUN_ID [--json]` — run summary

Human output: name, kind, pool kind, status, timestamps, generation, cost
incurred, cold/warm/expected remaining estimates with forecast confidence.

```bash
uv run lmpool status 01K0... --json
```

### 3.5 `progress RUN_ID [--json]` — count-based progress

Counts by status for parts, work units, and attempts — including
record-weighted progress for annotation runs.
Accepted-part targets appear in JSON progress. Excluded parts count toward
terminal execution progress without being counted as successful output.

### 3.6 `parts RUN_ID [--json]` — per-part detail

Reports each part's id, status, and cost. The human renderer shows `-` in
its model column; use `work-units` or `attempts` to inspect actual models.

### 3.7 `failures RUN_ID [--json]` — typed failure list

One line per failure: part, stage (`validation` / `scheduling` / `dispatch` /
`execution`), reason code, retryable flag, message. No opaque strings — every
failure is classified.

### 3.8 `attempts RUN_ID [--json]` — attempt history

Every provider attempt (including rejected-and-retried ones) with model,
cost, token counts, failure codes, and reconciliation status.

### 3.9 `work-units RUN_ID [--json]` — the planned work

Planned work units (single, split chunks, reducers) with status, model,
cost — useful for seeing how a big part was decomposed.

### 3.10 `revisions RUN_ID [--json]` — config audit trail

Every configuration revision of the run with semantic and pool fingerprints:
which revision governed each attempt, what changed on rerun.

### 3.11 `annotations RUN_ID [--by-record]` — annotation projection

The annotation compiler's domain projection over run state: accepted
annotations as record mappings. `--by-record` re-keys them by record id
(works only for projections that expose id-keyed records).

```bash
uv run lmpool annotations RUN_ID --by-record
uv run lmpool result RUN_ID --format jsonl > annotated.jsonl   # dataset export
```

### 3.12 `judges RUN_ID [--json]` — panel projection

Per-judge status for `panel` jobs: rater and consolidator outcomes, model,
cost.

### 3.13 `graph RUN_ID [--json]` — graph projection

Node states for `graph` jobs: active branches, per-node cost, which nodes are
blocked on which.

### 3.14 `result RUN_ID [--part PART] [--format json|jsonl]`

The final result. Succeeds on `succeeded` and `partially_failed` (typed
partial outcome with structured failures for the rest). On a nonterminal run
it raises `JobNotCompleteError`; use `status` to see the current state.

```bash
uv run lmpool result RUN_ID                      # whole-run JSON
uv run lmpool result RUN_ID --part contracts/acme.txt
uv run lmpool result RUN_ID --format jsonl       # one JSON line per item
```

### 3.15 `cancel RUN_ID` — durable cancellation

Records cancel intent (`cancel_requested`), stops dispatch, cancels active
calls and provider batches where possible, and settles to `cancelled` after
reconciliation. Work the provider finished meanwhile is recorded and billed
honestly.

```bash
uv run lmpool cancel RUN_ID
```

### 3.16 `resume RUN_ID` — rerun failed and unfinished work

Creates a new attempt generation, equivalent to `rerun RUN_ID --failed` under
the captured configuration, with the additional requirement that
`resume.enabled: true` (the default). Accepted checkpoints and exclusions survive.
An active worker lease or nonterminal provider batch raises `LeaseConflictError`.
Failed settled batch work can be submitted again and incur new cost.

For crash recovery of pending work, restart the worker against the **same state
and index**, as in the [recovery recipe](#4-common-recipes). The worker reattaches
stored provider batches without creating a rerun generation. Online recovery is
at-least-once: an in-flight call may repeat. Direct `pool.attach(snapshot)` and
example projects' custom `resume` commands are separate APIs; see the
[batch guide](../../lmpool-batch/docs/guide.md#3-submit-now-and-reattach-later).

```bash
uv run lmpool resume RUN_ID
uv run lmpool worker --once
```

### 3.17 `rerun RUN_ID (--failed|--all|--parts P1,P2) [--pool POOL]`

Creates a new attempt generation. Mutually exclusive selection (required):

| Flag | Scope |
|---|---|
| `--failed` | failed/unfinished/cancelled parts; accepted parts stay checkpoints |
| `--all` | everything from scratch (full new cost — always explicit) |
| `--parts p1,p2` | selected parts plus their transitive dependents |

`--pool` swaps the pool config for the new generation (e.g. raise a cost
limit); the change is validated against the stored workload and recorded as a
new revision. Incompatible semantic changes fail loudly; a rerun is refused
while a live provider batch is unsettled.

```bash
uv run lmpool rerun RUN_ID --failed --pool pools/higher-limit.yaml
```

### 3.18 `watch RUN_ID [--poll-interval SECS]` — stream status

Prints one JSON `RunView` per change until the run is terminal. Polling uses
`runtime.watch.poll_interval_seconds` (built-in `1s`), overridden by the flag;
`SECS` must be a finite number greater than zero, for `worker` too. Closing
it changes nothing — it is a viewer, not the executor.

```bash
uv run lmpool watch RUN_ID --poll-interval 2
```

### 3.19 `worker [--state PATH] [--index PATH] [--once] [--poll-interval SECS]`

The durable execution loop. Uses the explicit `--state` DB, otherwise workspace
`runtime.state.path`, otherwise discovers state databases in the selected index.
It claims runnable runs under a lease, advances
them (plan → execute → settle), heartbeats, and releases. One failing
database is logged and skipped, never fatal.

```bash
uv run lmpool worker                       # foreground loop
uv run lmpool worker --once                # single sweep (cron-friendly)
uv run lmpool worker --state .lmpool/runs.db
```

Lease fencing protects each **run**, with a default stale threshold of
120 seconds without a heartbeat. Different runs in the same database can
have different worker owners. A worker discovers all indexed databases;
you do not need one worker per database.

`--poll-interval` overrides `runtime.worker.poll_interval_seconds` (built-in
`1s`). This is separate from provider batch polling. Database claimants must
agree on the recorded lease policy; see [host settings](configuration.md#host-settings).

One worker shares deployment quotas across its run services through a
process-local `PoolRuntime`. Separate worker processes do not share those
quota ledgers. Partition deployment capacity between processes or provide
external coordination when enforcing an account-wide quota. Embedded workers
in the same process can share an explicitly supplied runtime.

### 3.20 `batches orphans` — inspect unreferenced Anthropic batches

This operator command compares the recent active Anthropic Message Batches in
the account selected by a **direct batch pool file** with provider batch IDs
recorded in the selected existing durable state databases. It prints JSON candidates by
default and does not cancel anything. The command does not load workspace
defaults, so use the exact pool document that selects the intended Anthropic
credential/account.

```bash
uv run lmpool batches orphans \
  --pool pools/anthropic-batch.yaml --model batch-haiku \
  --index .lmpool/run-index.db --since 24h
```

Anthropic lists workspace batches but does not expose lmpool's submission key.
A candidate is therefore *unreferenced by the selected local state*. The provider
may also contain work created by another application. Review its ID, creation time
and request count first. Include every database using this account: `--index`
reads all databases in that index, and repeatable `--state` adds explicit files.
At least one of these selectors is required. All generations are checked,
including terminal runs. Missing files, incompatible schemas or malformed
snapshots stop the scan; inspection never creates or upgrades a database.

Stop submitters and workers before cleanup. Standalone snapshot files and
databases outside the selection are not checked, and remote listing alone cannot
establish ownership. To
request cancellation, repeat the command with every exact ID you intend to
cancel; the command rescans and rechecks state before each remote request:

```bash
uv run lmpool batches orphans \
  --pool pools/anthropic-batch.yaml --model batch-haiku \
  --index .lmpool/run-index.db --since 24h --cancel msgbatch_012345
```

`--since` accepts whole-hour or whole-day windows such as `24h` and `7d`.
`--max-batches` defaults to `1000`; if the scan reaches that cap before its
time boundary, it fails rather than returning an incomplete candidate list.
Cancellation requests may return `cancelling`; they do not erase results or
charges for requests already processed. Only Anthropic supplies this discovery
capability among the installed adapters; unsupported providers fail explicitly.
The API contract follows Anthropic's [batch listing reference](https://platform.claude.com/docs/en/api/http/messages/batches/list).

### 3.21 `schema {job|pool}` — print JSON Schema

```bash
uv run lmpool schema job    # job document schema (all kinds)
uv run lmpool schema pool   # pool config schema
```

For editor validation and tooling.

### 3.22 `export [RUN_ID ...] [--state PATH] [--index PATH] [--out FILE] [--events-limit N]`

Exports contain workload outputs and attempt/failure details. They are intended
for readers authorized to see that run's data; `trace_config.capture_content`
does not redact them. See [run data retention](guide.md#4-submit-from-python)
for captured-input and evidence-snapshot behavior.

Exports a complete run document (status, progress, parts, work units,
attempt details, failures, revisions, events) for archiving and analysis. With no
run ids, exports every run known to the index (or `--state` DB); unknown ids
are a loud error. Rebuilds the snapshot each time — re-export to pick up new
state.

```bash
uv run lmpool export RUN_ID --out runs.json
uv run lmpool export --out all-runs.json --events-limit 5000
```

`--events-limit` overrides `runtime.export.events_limit` (built-in `2000`,
maximum `5000`). Workspace export pagination/query defaults are described in
the [host option table](configuration.md#host-settings).

### 3.23 `exclusions RUN_ID [--json]` — early-stop decisions

Lists current excluded parts, their decision generation, accepted-result
target and accepted-output revision/hash proofs. These are separate from
ballots, failed attempts and cancellations. Selective reruns retain decisions;
rerun-all resets them. An explicitly selected excluded part requires rerun-all
or a new submission.

```bash
uv run lmpool exclusions RUN_ID --json
```

### 3.24 `ballots RUN_ID [--json]` — raw judge evidence

Lists immutable accepted judgments and local recusals, with judge identity,
presentation order, candidate origin, raw verdict evidence and protocol identity.
Selective reruns retain accepted ballots; missing or excluded judgments are
not fabricated. The command reads durable evidence without contacting providers.
For a graph, use the judge child run id shown by `graph RUN_ID`.

```bash
uv run lmpool ballots RUN_ID --json
uv run lmpool ballots RUN_ID --state .lmpool/runs.db --json
```

### 3.25 `config {list|schema|validate|resolve}` — workspace configuration preview

```bash
uv run lmpool config schema
uv run lmpool config list
uv run lmpool config validate --config lmpool.yaml
uv run lmpool config validate --config lmpool.yaml --strict
uv run lmpool config resolve --config lmpool.yaml --job job.yaml
```

These commands inspect workspace defaults without compiling workloads, opening
workload sources, constructing provider clients or creating runs/databases.
`validate --job job.yaml` also checks the selected pool, common job policies and
the compiler's declared request fields. `--strict` checks inactive defaults and
named pools too, and rejects sections with no implemented consumer.

The workspace selector is `--config`, then `LMPOOL_CONFIG`, then `./lmpool.yaml`.
Only the invocation directory is searched. A missing selected file fails; an
absent conventional file uses built-in defaults. Relative settings use the
declaring document's directory. Shell values override the invocation directory's
`.env`, independently of the workspace file's location. Conflicting `--config`
flags fail.

Results include winning/displaced origins, path bases, registered identities and
redacted preserved sections. Opaque metadata, provider options and unknown values
are omitted from the diagnostic fingerprint. That fingerprint is for inspection;
it is not a durable execution identity. Schemas describe resolved scalar domains;
explicit `${VAR}` / `${VAR:-fallback}` references are expanded once before owner
validation. `LMPOOL__...` overrides address registered scalar defaults only;
use YAML/Python for objects and sequences.

Inspection reports `execution_ready: false` because it does not compile workload
sources or plan capacity. `validate JOB`, `plan JOB` and `run JOB` consume the
same workspace defaults and named pool selectors, and accept `--config`.
Graph inspection reports each node's effective controls. Submission freezes
node configuration at parent acceptance and records effective request/policy
values plus owner identities atomically with the run. Workers restore those
captured values. Workers accept `--config` for current host settings. Provider profiles bind through
`models[].connection_profile`; endpoint/account values freeze at acceptance and
credential env references resolve at runtime. `runtime.state`, `runtime.sqlite`,
`runtime.worker`/`watch` and existing input budgets use the same typed resolver.
Explicit invocation flags override these defaults. Shared database claimants
must agree on lease policy; host settings never replace accepted job semantics.
Run schema 7 is forward-only and rejects earlier state databases.
See [workspace examples](guide.md#7-preview-workspace-configuration).
See [Unified configuration](../../../.process/SETUP.md#configuration) for domain defaults, pure-helper
registration, quota/export/tabular policy and current capture versions.

---

## 4. Common recipes

**Long batch job, laptop rebooted overnight:**

```bash
uv run lmpool run jobs/big-annotation.yaml
uv run lmpool worker            # Ctrl-C anytime; state is durable
# ...reboot...
uv run lmpool worker            # reattaches provider batches, collects results
uv run lmpool result RUN_ID --format jsonl > out.jsonl
```

**One part failed, keep the rest:**

```bash
uv run lmpool failures RUN_ID                 # which part, why
uv run lmpool rerun RUN_ID --parts that-part
```

**Raise the cost ceiling mid-project:**

```bash
uv run lmpool rerun RUN_ID --failed --pool pools/raised-limit.yaml
```

**Post-mortem without repo access:**

```bash
uv run lmpool export RUN_ID --out postmortem.json
# Attach postmortem.json to the ticket for inspection.
```

**Local preflight:**

```bash
uv run lmpool validate job.yaml && uv run lmpool plan job.yaml
```

---

## 5. Cheat sheet

| Command | Object | Key flags |
|---|---|---|
| `validate` | job file | `--config` |
| `plan` | job file | `--config` |
| `run` | job file | `--state` `--index` `--config` |
| `status` `progress` `parts` `failures` `attempts` `work-units` `revisions` `judges` `ballots` `graph` `exclusions` | run id | `--state` `--index` `--json` |
| `annotations` | run id | `--state` `--index` `--by-record` |
| `result` | run id | `--part` `--format json\|jsonl` |
| `cancel` `resume` | run id | `--state` `--index` |
| `watch` | run id | `--poll-interval` |
| `rerun` | run id | `--failed \| --all \| --parts` `--pool` |
| `worker` | — | `--state` `--index` `--once` `--poll-interval` |
| `batches orphans` | direct batch pool + selected local state | `--model` `--state` `--index` `--since` `--cancel BATCH_ID` |
| `schema` | `job` \| `pool` | — |
| `export` | run ids (optional) | `--state` `--index` `--out` `--events-limit` |

Job, run, worker and export commands accept `--config PATH`; `config list` and
`config schema` inspect installed owners rather than a selected workspace.

## 6. Troubleshooting and recovery

Run these commands beside your job files. Replace `RUN_ID` with the value from
`Run created: <run-id>` and use the same `--state` or `--index` throughout.
The commands in this table inspect local state unless their action explicitly
starts a worker; a provider-backed worker can incur cost.

| Symptom | Diagnose | Next action |
|---|---|---|
| Run stays `pending` | `uv run lmpool status RUN_ID --state runs.db --json` | Submission records work. Start `uv run lmpool worker --state runs.db`; `watch` only observes |
| Worker `--once` exits but work remains | `uv run lmpool parts RUN_ID --state runs.db --json` | One sweep may defer batch/dependency work. Keep a worker running until terminal |
| Missing run ID / `RunNotFoundError` | Check the submission's `Run created:` line; `uv run lmpool export --state runs.db --out runs.json` lists that database's runs | Reuse the printed ID. Submitting again creates a separate run and potential duplicate work |
| Wrong state/index location | `uv run lmpool status RUN_ID --state /absolute/path/runs.db` | Use the job's `state.path` (relative to the job), or the exact `--index` used at submission; check `LMPOOL_RUN_INDEX` |
| Lease conflict | `uv run lmpool status RUN_ID --state runs.db --json` | Let the current worker finish, or stop it cleanly. After a crash, a worker can reclaim a stale run lease (default 120 seconds without heartbeat) |
| Output rejected / partial failure | `uv run lmpool failures RUN_ID --state runs.db --json` and `attempts` | Inspect validation reasons. Retry failed work after correcting an eligible pool issue; changed prompts/schemas need a new job submission |
| Missing compiler / restoration unavailable | Inspect `status RUN_ID --state runs.db --json` and the worker exception naming the recorded compiler identity | Install the compatible plugin in the worker environment and restart against captured state; original job files are not required |
| Missing provider / SDK | `uv run lmpool plan job.yaml` | Install the adapter/extra in the same environment and verify the provider identifier in [setup](../../../.process/SETUP.md) |
| Capability unavailable | `uv run lmpool plan job.yaml` | Select a provider supporting the requested operation; e.g. Jev decisions cannot use completion backends, and decision-only providers cannot run batch pools |
| Batch appears stalled or times out | `uv run lmpool work-units RUN_ID --state runs.db --json` and `failures` | Keep a worker polling; inspect provider state/limits. Durable workers settle expired remote work via cancellation. A direct `pool.complete` timeout instead carries a snapshot to persist and reattach or explicitly cancel |

Use your actual database path in place of `runs.db`. An existing accepted run
recovers from its captured inline workload and pool revision. Editing or deleting
the original source/pool file changes neither recovery nor accepted outputs.

| Operation | Accepted outputs and exclusions | Execution |
|---|---|---|
| `resume RUN_ID` | New generation for failed/unfinished/cancelled work under recorded configuration; accepted checkpoints and exclusions survive | Requires resume enabled; rejects live batches/active leases; run a worker |
| `rerun RUN_ID --failed` | New generation for failed/unfinished/cancelled parts; accepted checkpoints and exclusions survive | Run a worker; optional `--pool` must be compatible |
| `rerun RUN_ID --parts p1,p2` | Resets selected parts and dependent outputs; unrelated accepted work and exclusions survive | Run a worker; selecting an excluded part fails |
| `rerun RUN_ID --all` | Resets accepted work and exclusion decisions; the same captured acceptance target applies again | Run a worker; provider work can be billed again |
| `run changed-job.yaml` | Independent run capturing new inputs/instructions/pool; previous run stays inspectable | Run a worker; use this for semantic source/configuration changes |

Inspect outcomes before choosing an action:

| State/evidence | What it means | Read next |
|---|---|---|
| `pending` / `running` | Work is queued or executing; an unreturned output is still missing | `status`, `progress`, `parts` |
| `planning` / `ready` / `waiting` | Planning, dispatchable work, or deferred work such as a provider batch | `parts`, `work-units`; keep a worker running for deferred wakeups |
| `succeeded` | Execution settled; acceptance targets may have excluded remaining parts | `result`, `exclusions`; success does not imply full ballot/candidate coverage |
| `partially_failed` | Some accepted outputs and some failures | `result` for `items` and structured `failures`; `rerun --failed` retains accepted work |
| `failed` | No usable complete outcome; do not treat missing outputs as empty strings | `failures`, `attempts`, `parts` |
| `cancel_requested` / `cancelled` | Worker must settle remote work / cancellation has settled | `status`, `attempts`; already completed provider work can still be billed |
| Excluded part | Intentionally undispatched after a target; neither accepted evidence nor provider failure | `exclusions`; selective reruns preserve it, rerun-all resets it |

For example, a partial completion result has `status: "partially_failed"`,
`items: {"accepted-part": "accepted text"}` and a nonempty `failures` list.
A missing or excluded part has no invented text entry. A rejected attempt is
visible in `attempts` and becomes an accepted result only if a later attempt
passes validation. Annotation partial decoding requires explicit
`allow_partial=True`; calibration expected manifests retain missing slots.

Closing a local batch pool, viewer or submitting terminal does not cancel remote
provider work. For direct batch operations, persist the latest snapshot before
reattaching or requesting cancellation; see the [batch guide](../../lmpool-batch/docs/guide.md#3-submit-now-and-reattach-later).
Use `cancel RUN_ID` and a worker for durable cancellation.
