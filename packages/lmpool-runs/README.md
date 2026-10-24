# lmpool-runs

[User guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/guide.md)

References: [CLI commands and recovery](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/cli.md),
[workspace/job/host configuration](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/configuration.md)
and [compiler/service integration](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/integration.md).

Durable declarative workloads for [lmpool](https://github.com/hosamsh/lmpool/tree/master/packages/lmpool): job specs, the job
compiler plugin registry (`lmpool.job_compilers` entry points), source
resolution, transactional SQLite run persistence, the composed
`RunService`/`IndexedRunWorker`, and the `lmpool` CLI.

`lmpool config schema`, `config validate [--strict]`, and
`config resolve --job job.yaml` preview workspace YAML/env defaults with redacted
origins and compiler capability checks. Python exposes `ApplicationConfig`,
`resolve_configuration` and the bounded `inspect_configuration` adapter.
`validate JOB`, `plan JOB` and `run JOB` consume the same resolved defaults and
accept `--config`. Submission captures effective request/failure/resume policy,
compiler and request-owner identities, and pool payloads; graph nodes freeze at
parent acceptance. Recovery uses that snapshot without workspace/env expansion.
Provider-owned connection profiles now capture endpoint/account settings and
credential references in envelope version 3. Provider clients resolve keys
lazily. Typed host `RuntimeConfig` also composes workspace/env state/index paths,
SQLite waits, coherent worker leases, polling and existing input budgets through
CLI, services and indexed workers. Run schema 7 rejects older databases; host
settings remain separate from captured job semantics. See the
[workspace preview guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/guide.md#7-preview-workspace-configuration).

- A **job** is the immutable definition; a **run** is its durable execution
  instance.
- Submission resolves the job into a versioned workload envelope
  (`WorkloadEnvelope`) captured atomically with run creation. Recovery
  rebuilds from the envelope plus the recorded configuration revision —
  original source and pool files are provenance, never the recovery
  authority.
- Programmatic submission takes typed `CompletionJobSpec(pool_config=...)`:
  use `request_options=RequestOptions(...)` for presence-aware request controls.
  `RunService(application_config=..., env=...)` takes explicit application inputs;
  Python services never discover workspace files. Another worker reconstructs
  the accepted workload without those application inputs.
- Dependency scheduling lives in a standalone collaborator
  (`DependencyCoordinator` over a `DependencyStore` port); export/queries are
  callable from Python via `export_run_documents` without the CLI.
- Independent unsplittable online jobs support typed `ExecutionSpec` or
  top-level `execution.stop_after_accepted` and `max_parallel_parts`.
  Targets count accepted provider-eligible logical parts, bound dispatch
  waves and persist separate `EXCLUDED` states with accepted-output proofs.
  Local outputs do not consume the target. `RunService.acceptance`,
  `exclusions`, `progress` and results expose coverage; the thin
  `lmpool exclusions RUN_ID --json` command reads decisions. Dependencies,
  splitting, graphs and provider batch reject targets. Selective reruns
  retain exclusions; rerun-all resets them.

Optional compilers can declare `graph_job` and provide typed graph input
materialization. These nodes own ordinary child runs, preserving the full
run engine's local/multipart/dependent semantics. Parent association is
transactional; `graph_node_runs` and projected results expose child ids,
while attempts/ballots stay with the child. Failed-only parent retry retains
child checkpoints; selected/all reset nodes get fresh children. See the
[adjudication runs guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-adjudication/docs/runs.md).

`RunService.evidence_snapshot(run_id)` reads captured inputs/compiler identity,
accepted output revisions/hashes, actual unit identities, ballots, exclusions
and child associations in one SQLite transaction. Selectively retained units
may have historical generations when their accepted output associations remain
valid. Optional consumers should use this public API instead of assembling
separate reads. The [calibration plugin](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/runs.md)
adds zero-cost local evaluation/application jobs, expected-manifest graph inputs,
and benchmark-bound evidence export without changing core/runs dependencies.

Workload file, folder and ZIP sources have finite resource budgets. The defaults
are owned by `lmpool_runs.limits.SourceLimits`; applications can pass `limits=`
to the source loaders or `JobSourceResolver`, and `source_limits=` to
`RunService` for submission. Limits are positive integers and measure encoded
bytes, rather than characters.

| Resource | Default |
| --- | --- |
| Individual file or ZIP container | 16 MiB |
| Include patterns per folder/archive | 128 |
| Selected files / scanned folder entries / folder depth | 10,000 / 20,000 / 64 |
| Selected folder bytes | 64 MiB |
| ZIP entries / central-directory bytes | 10,000 / 4 MiB |
| Individual ZIP member / total declared decompressed bytes | 16 MiB / 64 MiB |
| Cumulative source text per resolver | 128 MiB |

Folder counts deduplicate overlapping include matches; traversal counts include
unmatched entries. ZIP metadata budgets include unmatched members and directory
entries. ZIPs use stored or deflated compression on a single disk; ordinary and
fixed-record ZIP64 archives are supported. Metadata is checked before payload
reads, and actual reads remain bounded after size checks. Sources remain
confined to their declared roots.

Pool files are explicitly selected application configuration. Standalone and
graph-node pools may live outside the job directory, using relative, absolute
or symlink paths. Submission captures their resolved payloads; recovery does
not reopen them. Workload sources retain their declared confined roots.

Typed completion part metadata is captured and restored with the workload.
Declarative parts accept a `metadata` mapping; `split` may be declared there
or as the part's `split` field, with conflicting declarations rejected.
Unknown configuration extensions survive capture; typed configuration fields
remain authoritative when replacing a parsed configuration.

Online jobs default to dispatching at most the sum of their configured model
parallel request limits. Remaining logical parts wait in runs before entering
per-call capacity waits. Set `execution.max_parallel_parts` to choose an
explicit part limit; it also bounds local orchestration tasks. Provider batch
submission retains its separate scheduling policy.

Job/pool documents and structured workload sources use the shared parsers in
`lmpool.documents`. `DocumentLimits` defaults to 16 MiB input, depth 64,
100,000 nodes, 64 MiB expanded UTF-8 string bytes (keys and values), 100 YAML
alias references and 10,000 JSONL records. Expanded alias occurrences consume
the node/string budgets before YAML construction. JSONL totals share a node
budget and errors identify the physical line. Non-blank JSONL lines must be
objects; annotation YAML records must also be mappings.

Parsing preserves unknown JSON-compatible fields and rejects duplicate keys,
cycles, non-finite numbers, non-string keys and YAML-only values such as dates,
binary data or sets. Quote date strings. `.json` files use strict JSON; YAML
files also recognize complete JSON objects/arrays with JSON numeric semantics.
`load_job_spec(..., limits=..., document_limits=...)` controls the document read
and any pool document compilation still opens; `load_pool_config(..., limits=...)`
takes `DocumentLimits`. `RunService(..., source_limits=..., document_limits=...)`
applies host-owned policies to source resolution and to every pool it reads:
submission and preview (including graph node pools) and rerun replacement
pools. Job fields cannot raise these
budgets. Rejection reports the source, limit and threshold before a run is
created or provider work is dispatched. Recovery uses captured inline content
and does not reread sources or apply current file-loading policies to them.

```
uv add lmpool-runs
```
