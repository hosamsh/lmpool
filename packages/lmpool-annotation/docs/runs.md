# `lmpool-annotation[runs]` user guide

[Guide index](../../../README.md) · [Setup](../../../.process/SETUP.md) · [Glossary](../../../.process/SETUP.md#terms)

The optional `lmpool-annotation[runs]` integration provides the
`kind: annotation` compiler plugin for `lmpool-runs`. It prepares and validates
records through the annotation library, then gives the resulting workload to
the normal durable run service.

## 1. Install and declare an annotation job

```bash
uv add "lmpool-annotation[runs]" "lmpool-providers[openai]"
export OPENAI_API_KEY=...  # or use .env with the CLI
```

The installation includes the runs and annotation packages. The plugin is
discovered through the `lmpool.job_compilers` entry-point group in the same
environment as the CLI or worker. Save the online `pool.yaml` from the
[lmpool guide](../../lmpool/docs/guide.md), then create these files beside it:

<!-- doc-test: file=records.yaml -->
```yaml
# records.yaml
records:
  - {id: review-1, text: Excellent service.}
  - {id: review-2, text: Arrived late.}
```

<!-- doc-test: job=job.yaml -->
```yaml
# job.yaml
name: review-sentiment
kind: annotation
pool: pool.yaml
job:
  tasks:
    - name: sentiment
      output_field: sentiment
      output_type: string
      vocabulary: [positive, negative]
  source: {kind: yaml, path: records.yaml}
```

## 2. Validate, submit, and inspect records

Commands run beside the saved files. `validate` and `plan` make no provider
calls; the worker performs live work. Replace `RUN_ID` with the ID printed by
`run`. A single worker sweep may leave more work; keep the worker running for
larger jobs.

<!-- doc-test: cli -->
```bash
uv run lmpool validate job.yaml
uv run lmpool plan job.yaml
uv run lmpool run job.yaml --index .lmpool/run-index.db
uv run lmpool worker --state .lmpool/runs.db --index .lmpool/run-index.db --once
uv run lmpool status RUN_ID --state .lmpool/runs.db --index .lmpool/run-index.db --json
uv run lmpool annotations RUN_ID --state .lmpool/runs.db --index .lmpool/run-index.db --by-record
uv run lmpool result RUN_ID --state .lmpool/runs.db --index .lmpool/run-index.db --format jsonl
```

The `annotations --by-record` projection associates each record ID with its
accepted fields. Look for `review-1` and `review-2` and their `sentiment` labels;
provider labels vary. One representative JSONL record is
`{"id": "review-1", "annotations": {"sentiment": "positive"}}`.
JSONL exports one accepted annotation item per line.
Failed records stay visible through `failures` and progress rather than receiving
invented labels. See [partial-result recovery](../../lmpool-runs/docs/cli.md#6-troubleshooting-and-recovery).

The default run database is `.lmpool/runs.db` beside `job.yaml`. Submission
captures an inline workload envelope with the resolved records, task
definitions, and pool revision. Recovery uses that recorded state, so the
original YAML files are provenance. Annotation results and record-weighted
progress are projections of the same run; use `status`, `progress`,
`failures`, `resume`, `rerun`, and `cancel` from
[lmpool-runs](../../lmpool-runs/docs/guide.md).

## 3. Scale sources and ordering

`job.tasks` may be an inline list, a task YAML path, or a folder selection
such as `{root: tasks, include: ["**/*.yaml"]}`. `job.source.kind` accepts
`yaml`, `jsonl`, or `folder`; sources support field selection, record IDs,
partitioning, ordering, and content fields.

All task/record paths and symlink targets must stay inside the job directory.
Folder members must stay inside their selected folder; escaping task includes
and record includes are rejected before provider work or durable acceptance.
For ordered context within each partition, add:

```yaml
job:
  partition_by: conversation_id
  order_by: turn
  batching: {max_records: 10, oversized_record: error}
  sequencing:
    output_field: sentiment
    max_previous_records: 5
    max_tokens: 500
```

These keys extend the `job:` block above. Each partition forms its own
dependency chain; accepted prior annotations provide bounded context. The
compiler also accepts `job.prompt` guidance and `job.request.max_output_tokens`
(a positive integer, or `null` to use the default output reservation). Batching
or sequencing settings do not change this output cap. The previous flat and
execution-nested output-cap locations are rejected with the canonical path.
This block uses core `RequestOptions` validation and a core-generated schema
for output cap, temperature, reasoning effort, expansion and preferences.
The compiler owns the response schema. For reasoning models, set
`job.request.reasoning_effort: low` to leave more room for annotation JSON.
Online jobs can opt into [bounded retries](../../lmpool-runs/docs/configuration.md#reasoning-and-truncated-output)
with `job.request.output_token_expansion.enabled: true`. Batch jobs use a fixed cap.
`job.validation.allow_extra_annotations` defaults to false and governs both schema
and acceptance. `job.batching.capacity_fraction` defaults to 0.9; explicit token
caps must fit public capacity after sequencing context and wrappers are reserved.
Root `execution.max_parallel_parts` bounds generic concurrency.
An online or provider batch pool may back the job. The plugin declares a
durable `CompilerIdentity`; restoring a run without the same compatible
compiler fails with `RestorationUnavailableError`. The annotation compiler
contract is version 3; older runs require their original compatible compiler.

## 4. Compiler integration

The annotation package owns `AnnotationCompiler` and its
`lmpool.job_compilers` entry point. The compiler uses the public
`prepare_annotations` API; prompting, batching, validation and sequencing stay
in the annotation library. The base library can be used without the runs extra.
See the [configuration option reference](runs.md#configuration-defaults)
for the complete annotation job settings.

## Configuration defaults

These settings belong under an annotation job's `job:` mapping. Reusable defaults go under `job_defaults.kinds.annotation.job` when runs workspace configuration is used.

| Path | Default or constraint | Purpose |
|---|---|---|

| `job.batching` | Annotation: fraction `0.9`, no explicit caps, oversized policy `error` | `capacity_fraction` in `(0,1]`, positive `batch_input_tokens` / `hard_record_tokens` / `max_records`, or `null` for derived/uncapped values; `oversized_record: truncate` opts into truncation |
| `job.validation.allow_extra_annotations` | `false` | Permit extra annotation fields while validating required task values and IDs |
| `job.prompt` | Annotation-owned prompt defaults | System/data-context/rule guidance |
| `job.sequencing` | Off | Annotation `output_field`, prior-record/token bounds and context `heading` / `instruction`; ordering retains numeric order |

For example, with `uv add lmpool-annotation[runs]`, extend the workspace's
`job_defaults.kinds` mapping with:

```yaml
annotation:
  job:
    request: {max_output_tokens: 256}
    batching: {capacity_fraction: 0.9, max_records: 100}
    validation: {allow_extra_annotations: false}
```

An annotation job still supplies its tasks and records. See the
[annotation walkthrough](runs.md#3-scale-sources-and-ordering)
for sources, partitions and sequencing; the [adjudication guide](../../lmpool-adjudication/docs/runs.md)
for judging/generation defaults; and the [calibration plugin guide](../../lmpool-calibration/docs/runs.md)
for local evaluation/application inputs. Missing optional owners fail explicitly.

## Troubleshooting and next steps

| Symptom | Inspect | Next action |
|---|---|---|
| Unknown annotation job kind | Installed compiler plugins in submitter and worker | Install `lmpool-annotation[runs]` in both environments |
| Rejected annotation output | `failures RUN_ID` and `annotations RUN_ID --by-record` | Correct eligible execution problems before rerunning failed parts; new prompts/schemas require a new submission |
| Partial decoded records | Accepted items and missing/failed groups | Opt into partial projection explicitly; never replace missing labels with empty accepted output |

Use the same state/index for all commands. See [run recovery](../../lmpool-runs/docs/cli.md#6-troubleshooting-and-recovery)
for leases, worker restart and captured-input restoration.

[Guide index](../../../README.md) · [Next: run lifecycle](../../lmpool-runs/docs/guide.md)

