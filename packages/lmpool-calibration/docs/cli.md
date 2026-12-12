# Calibration CLI reference

Use the local file commands below with saved evidence. Start with the
[calibration walkthrough](../README.md) for a complete first result.

## Local calibration files

Install `lmpool-calibration` to use `lmpool calibration`. The saved-file
commands reject `--config` and work without runs or workspace settings.

Run `uv add lmpool-calibration` to install it. In the workspace prefix commands
with `uv run`.
Its benchmark/evidence/manifest inputs accept JSON or YAML. The
[benchmark recipe](benchmarks.md)
creates the files used below, with exact task/candidate receipts and a declared
expected population. Only `gate --run-job` requests job execution.

Structured inputs must be application-selected regular UTF-8 files. `.json`
files use strict JSON; other suffixes use JSON-compatible YAML. Every command
accepts these positive-integer limits, applied separately to each structured
input (CSV is excluded):

| Option | Default |
|---|---|
| `--max-document-bytes` | 16,777,216 (16 MiB) |
| `--max-document-depth` | 64 |
| `--max-document-nodes` | 100,000 |
| `--max-yaml-aliases` | 100 |
| `--max-expanded-string-bytes` | 67,108,864 (64 MiB) |

An exceeded limit or malformed document exits with code 2, identifies the
source and reason, and leaves the requested report unwritten. Duplicate keys,
cycles, non-finite values and YAML-only types are rejected. These file commands
do not confine explicit paths to a source root.

### 1.1 `validate-benchmark BENCHMARK [--output FILE]`

Validates schemas, raw human judgments, resolved references and grouped splits,
then writes a summary with the computed fingerprint and resolved/unresolved counts.
Serialized references must agree with their humans and resolution policy.

```bash
uv run lmpool calibration validate-benchmark benchmark.json
```

### 1.2 `evaluate BENCHMARK EVIDENCE [--manifest FILE] [--split SPLIT] [--slice KEY] [--summary] [--output FILE]`

Writes a human-agreement/coverage report. `--slice` may be repeated; `--split`
accepts `guidance`, `development`, `fitting`, `selection` or `test`. The optional
manifest declares eligible, recused, failed, excluded and missing slots. Without
one, expected coverage is unknown even when every observed ballot is correct.
Use saved raw ballot documents, rather than a parent graph summary. The CLI does
not construct the expected population from observed ballots.

```bash
uv run lmpool calibration evaluate benchmark.json ballots.json --split test \
  --slice domain --manifest manifest.json --output report.json
```

Add `--summary` for a compact JSON view of agreement, coverage, exclusions and
unresolved counts. It preserves numerators, denominators and unknown reasons;
omit the flag for the complete audit report. Both views support `--output FILE`.

`--resampling POLICY.json` accepts a bounded JSON/YAML policy with `seed`,
`samples`, `confidence`, and `min_groups`. Resampling is off when omitted;
selected defaults are `0`, `1000`, `0.95`, and `2` respectively.

This command produces a report; it does not evaluate a `RegressionPolicy` or
turn an agreement score into a pass/fail exit code. Use `regression_comparison`
with independent protocol manifests and `evaluate_regression` from Python for
`pass`/`fail`/`insufficient_evidence`. Fitting and artifact application are also
Python APIs, with durable application available through the compiler plugin.

### 1.3 `import-judgments BENCHMARK CSV [--output FILE]`

Imports CSV judgments into the benchmark's existing case/schema/policy/split
definition and recomputes references. Required columns are `case_id`, `rater_id`
and a usable `label` or `score`, or explicit `unjudgeable=true`. Optional known
fields must have valid types; CSV booleans use `true`/`false`. Unknown columns
remain metadata. It writes the revised benchmark to stdout or `--output`.
`--max-csv-bytes` defaults to 16777216 UTF-8 bytes and `--max-csv-records`
to 10000 logical CSV records. Strict quoting and field-limit failures are explicit.

```bash
uv run lmpool calibration import-judgments benchmark.json humans.csv \
  --output revised-benchmark.json
```

### 1.4 `evaluate-probabilities BENCHMARK EVIDENCE [--manifest FILE] [--split SPLIT] [--summary] [--output FILE]`

Scores saved pairwise probability evidence with the same class coordinates and
per-case weights as the Python API. The summary retains Brier/log-loss values,
observation counts, non-finite statuses, ECE and exclusions. Probability coverage
is explicitly unknown; use the agreement report for manifest-bound coverage.

```bash
uv run lmpool calibration evaluate-probabilities benchmark.json ballots.json \
  --manifest manifest.json --summary
```

`--clipping-epsilon 0.001` explicitly chooses log-loss clipping; without it an
impossible event has an `infinite` status and a null value. Full output includes
reliability bins and per-order diagnostics. See the
[probability recipe](probabilities.md).

### 1.5 `gate BENCHMARK EVIDENCE [--policy FILE] [--baseline FILE] [--output FILE]`

Use saved candidate evidence for an evaluation gate. Supply `--baseline` for a
regression comparison. The command returns 0 for pass, 1 for fail, 2 for
insufficient evidence and 3 for a gate error. Use `--bundle FILE` in place
of the positional inputs to read a gate manifest. Adding `--run-job` runs the
bundle's job through `lmpool-runs` first and can incur provider charges.

### 1.6 Durable evaluation and application

Install `lmpool-calibration[runs]` to add the job kinds
`judge_calibration_evaluation` and `judge_calibration_apply` to the regular
`lmpool validate/run/worker/result` lifecycle. Both require online pool configs
and execute locally with zero provider cost. An application job must declare an
independent `job.context` for its input, plus `job.artifact` and scores or
distributions; compatibility is checked during local acceptance. See the
[durable guide](runs.md)
for complete files, graph ports and coherent evidence-bundle export.

For durable job commands, use the [runs CLI reference](../../lmpool-runs/docs/cli.md).
