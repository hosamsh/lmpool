# Durable execution and compiler integration

This reference covers runs services, compiler plugins and generic child execution. Start with the [runs guide](guide.md) and [CLI reference](cli.md).

## Acceptance targets and graph children

`CompilerRegistry.compile` binds typed `ExecutionSpec` to generic
`CompiledJob.acceptance_target`; use the registry for execution policies.
The target identifies eligible independent unsplittable parts in manifest
order and excludes `local_outputs`. Only standalone online jobs support it.
The coordinator bounds each wave by remaining acceptances and settles it
before continuing. Atomic `AcceptanceStore.exclude_pending` checks worker
ownership and generation, then records `EXCLUDED` part/unit transitions and
append-only `part.excluded` events containing accepted output revisions and
hashes. Schema v5 stays unchanged; runs imports no optional compiler.
Source-free recovery handles interruption between acceptance and exclusion.
Selective reruns retain decisions; rerun-all resets them. Public progress
counts exclusions as terminal without success credit, and contextual results
carry `AcceptanceProgress` and `ExclusionView` without inventing domain output.
See the [bounded policy](../../lmpool-adjudication/docs/runs.md#stop-after-accepted-results).

Optional compilers with `graph_job` execute as ordinary durable child runs
through `GraphJobExecutor`, sharing the parent's service, repository and quota
runtime. `CompilerRegistry.compile_graph_node` optionally calls a typed preview
hook; `CompiledJob.graph_input_materializer` and its explicit identity convert
accepted declared inputs into the normal inline child job. Graph compilation
walks dependencies before consumers and captures every node template/identity.
Child acceptance plus parent association is one fenced transaction in existing
events, with accepted upstream revision/hash evidence; the current run schema is v7.
Failed-only reset reuses child checkpoints. Selected/all reset creates fresh
children; descendants invalidate through existing dependency rules. Cost sync
records deltas once, and actual attempts/ballots remain child evidence.
`RunService.graph_node_runs` and contextual graph results expose child identities.
Generation-to-judging input handling stays in the optional compiler package;
core/runs imports none of it. Online and batch child pools are supported; graph
execution controls remain rejected. Batch snapshot reconciliation persists actual
accepted unit output/provider/model/usage transactionally, keeping configured
attempt identities and idempotent cost accounting. The same local/materialized
part contracts serve pairwise, adaptive tournament and generation batch jobs.

## Coherent evidence snapshots

`RunService.evidence_snapshot` is the generic coherent read boundary for captured
inputs, compiler identity, output revisions/hashes, accepted actual unit
identities, ballots, exclusions and child associations. One repository
transaction/offload pins the database snapshot. Validate retained historical
units against accepted part/output associations; current-generation equality is
not a valid requirement after selective reruns.

## Durable job compiler plugins

`lmpool-runs` discovers job compilers under `lmpool.job_compilers`. A compiler
that may be submitted and restored **must** declare `CompilerIdentity`.
Registration alone supports preview, but not durable restoration. Compilers
resolve source material at submission into an inline workload envelope;
recovery reads that envelope and the recorded pool revision, never the source
files. For a kind with only inline fields, the minimal shape is:

```python
from collections.abc import Mapping
from typing import Any
from lmpool import CompletionRequest, Message
from lmpool_runs import CompiledJob, CompilerIdentity, DeclarativeJobSpec
from lmpool_runs.compilers import IdentityJobProjections, InlineDocumentResolution
from lmpool_runs.resolution import JobSourceResolver

class TranslateCompiler(IdentityJobProjections, InlineDocumentResolution):
    kind = "translate"
    identity = CompilerIdentity(name="acme.translate", contract_version=1)

    def resolve_job(
        self, job: Mapping[str, Any], *, spec: DeclarativeJobSpec,
        resolver: JobSourceResolver,
    ) -> Mapping[str, Any]:
        return dict(job)  # inline fields only; resolve any file sources here

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob:
        text = spec.job.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("job.text must be a non-empty string")
        return CompiledJob(
            request=CompletionRequest(messages=(Message.user(f"Translate: {text}"),)),
            semantic_identity={"text": text},
        )
```

```toml
[project.entry-points."lmpool.job_compilers"]
translate = "acme_jobs.compilers:TranslateCompiler"
```

For file or folder inputs, `resolve_job` must use `JobSourceResolver` and
record provenance before submission; the [annotation compiler](../../lmpool-annotation/src/lmpool_annotation/runs/compiler.py)
is an example. A changed or missing compiler identity raises
`RestorationUnavailableError`. `JobKindDescriptor` optionally declares
schema, ports, and projection metadata for tooling.

## Durable state, errors, and logging

`RunService.sqlite(path)` and `IndexedRunWorker` own run execution and
resource cleanup. Use `async with` or `await aclose()`. The default job state
path is `.lmpool/runs.db`; the run index uses `LMPOOL_RUN_INDEX` or the XDG
state directory. `export_run_documents` exposes run export from Python. Run
methods such as `status`, `progress`, `parts`, `attempts`, `revisions`,
`resume`, and `rerun` correspond to the [CLI commands](../../lmpool/docs/cli.md).

Runs owns `RuntimeConfig` and its generated scalar schema. The same owner serves
YAML/env/Python; `runtime_config=` is host policy and `runtime=` is the borrowed
pool capacity ledger. Resolve the host before opening state/index connections.
`RunService.sqlite` does this composition; borrowed repositories and indexes
must already match. Indexed workers propagate host input/SQLite/lease policy
to every service they build. Runtime origins remain separate from captured
semantic configuration origins.

The schema-7 `worker_policy` singleton binds the first successful claim's
versioned lease schedule in the same write transaction as lease admission.
Different schedules fail before takeover, even for old heartbeats. Each worker
validates its own SQLite wait against the shared lease margin. Runtime policy
cannot weaken foreign keys, transactions, generation fences or evidence checks.
Tests simulate stale leases by aging stored heartbeat evidence; per-claim stale
threshold overrides and former public heartbeat constants have been removed.
Earlier schemas are rejected without mutation or a compatibility loader.

Pool errors live in `lmpool.errors`; run-only errors such as
`RunNotFoundError`, `LeaseConflictError`, and `RestorationUnavailableError`
live in `lmpool_runs.errors`. Configuration and capability mismatches fail
explicitly. Use `lmpool.logging.get_logger(component, context=...)` for
structured, namespaced logs instead of printing from application services.

## Deployment limits

The current release targets a single host:

- Durable state is SQLite. One worker serves every indexed database and many
  runs; there is no server database backend.
- Quota ledgers are process-local. One worker shares deployment quotas across
  its runs; separate worker processes do not coordinate, so split a
  deployment's limits between them or enforce account-wide quotas externally.
- The measured envelope is 1,000 parts in one run and 32 concurrent ten-part
  runs on one worker. Larger workloads are untested, not known to fail.
- Anthropic batch submission is at-least-once across a crash inside the submit
  window; OpenAI and Azure batches are found again by submission key. See the
  [batch guide](../../lmpool-batch/docs/guide.md#anthropic-message-batches). Durable
  Anthropic users can inspect recent unreferenced active batches, then select
  exact IDs for cancellation with the `lmpool batches orphans` command.
