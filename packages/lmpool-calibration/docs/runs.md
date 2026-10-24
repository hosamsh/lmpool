# lmpool-calibration[runs]

The runs plugin collects accepted AB/BA ballots, rejects invalid probability sums,
exports one coherent evidence snapshot with explicit missing/failed coverage, and
evaluates locally after source deletion. Durable application captures a portable
fitted artifact, preserves original scores, and exports an evidence snapshot with
zero provider calls or cost.

[Guide index](https://github.com/hosamsh/lmpool/blob/master/README.md) · [Setup](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md) · [Glossary](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md#terms)

Contents: [Install and declare a pool](#install-and-declare-a-pool) · [Evaluate saved evidence](#evaluate-saved-evidence) · [Apply a frozen correction](#apply-a-frozen-correction) · [Execution and recovery reference](#execution-and-recovery-reference) · [Graph inputs and expected evidence](#graph-inputs-and-expected-evidence) · [Export one coherent evidence bundle](#export-one-coherent-evidence-bundle) · [Troubleshooting and next steps](#troubleshooting-and-next-steps)

Durable local calibration jobs attach through `lmpool.job_compilers`. This
optional plugin imports public `lmpool`, `lmpool-runs`, `lmpool-adjudication` and
`lmpool-calibration` APIs; core and runs do not import the plugin.

| Kind | Captured inputs | Output |
|---|---|---|
| `judge_calibration_evaluation` | Benchmark, ballot evidence, optional expected manifest/split/slices/resampling | Human-agreement and coverage report |
| `judge_calibration_apply` | Fitted artifact, independent application context, scores/distributions | Original and corrected values plus artifact identity |

Both kinds require an online pool configuration and perform no provider work.
For benchmark/reference semantics, start with the
[helper guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/README.md).

## Install and declare a pool

```bash
uv add lmpool-calibration[runs]
uv add "lmpool-adjudication[runs]"  # also needed for a judging graph child
uv add "lmpool-providers[openai]"  # only for live OpenAI judging
```

Python 3.11 or newer is required. In this workspace use `uv sync` and `uv run`.
The following walkthrough creates local fixture inputs; its local jobs make no
provider calls. Save this online configuration as `pool.yaml`:

<!-- doc-test: pool=pool.yaml -->
```yaml
kind: online
tokenization: {kind: heuristic}
models:
  - name: local
    provider: openai
    model: judge-v1
    limits: {context_window: 8192, max_output_tokens: 512, max_parallel_requests: 2}
    pricing: {input_per_1m: 1, output_per_1m: 1}
```

## Evaluate saved evidence

Download the supplied [benchmark](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/fixtures/benchmark.json),
[ballots](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/fixtures/ballots.json) and
[manifest](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/fixtures/manifest.json) into the directory with
`pool.yaml`. Save the raw JSON contents as `benchmark.json`, `ballots.json` and
`manifest.json`. These are hand-authored offline fixtures; no judging or fitting
is required. To create your own inputs afterward, follow the helper's
[benchmark construction tutorial](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/benchmarks.md).

Save the evaluation job. A manifest supplies the expected population, so an absent
case or judge remains missing evidence. Without it, expected coverage is unknown.
Evaluation itself is a report, not a `RegressionDecision`.

<!-- doc-test: job=evaluate.yaml -->
```yaml
name: evaluate-saved-judge
kind: judge_calibration_evaluation
pool: pool.yaml
state: {backend: sqlite, path: runs.db}
job:
  benchmark: benchmark.json
  evidence: ballots.json
  manifest: manifest.json
  split: test
  slices: [domain]
```

Every `job` key above is consumed; an unknown key fails before capture instead
of being stored unused. Add `resampling: {seed: 7, samples: 200}` (also
`confidence`, `min_groups`) for seeded group-bootstrap intervals; the effective
values appear in the report's `metadata.spec.resampling` and its identity.

Save `evaluate.py` beside these files and run `uv run python evaluate.py`.
No provider credentials are needed; the configured model is a validation-only
placeholder. The service captures the inputs and executes local acceptance.

<!-- doc-test: script=evaluate.py -->
```python
import asyncio
import json
import sys
from lmpool_runs import RunService, load_job_spec

async def main():
    async with RunService.sqlite("runs.db") as service:
        submitted = await service.submit(load_job_spec("evaluate.yaml"))
        await service.advance(submitted.run_id)
        report = await service.result(submitted.run_id)
        assert report["judges"][0]["eligible_coverage"]["value"] == 1
        assert (await service.status(submitted.run_id)).cost == 0
        sys.stdout.write(json.dumps(report["judges"][0]) + "\n")
        return report

if __name__ == "__main__":
    report = asyncio.run(main())
```

Inspect `stable_agreement` and `eligible_coverage`: both are `2/2 = 1.0` in this
fixture. Missing evidence reduces coverage; agreement describes only observed,
resolved outcomes. This fixture cannot establish real-world judge quality.

The same local lifecycle is available through the regular CLI:

```bash
uv run lmpool validate evaluate.yaml
uv run lmpool run evaluate.yaml --index run-index.db
uv run lmpool worker --state runs.db --once
uv run lmpool result RUN_ID --state runs.db
```

Replace `RUN_ID` with the printed ID. Validation parses/compiles; report
computation occurs during local acceptance. Recovery uses captured inputs even
if original files are removed.

## Apply a frozen correction

This is a separate task. It needs only `pool.yaml`, a frozen artifact, and new
inputs with an independently known context. It does not require the evaluation
files or script. For a standalone format demonstration, save `make_artifact.py`
and run `uv run python make_artifact.py`. This tiny low-level fit is a fixture;
use the helper's `fit_correction` workflow for benchmark/split-certified fitting.

<!-- doc-test: script=make_artifact.py -->
```python
import json
from pathlib import Path
from lmpool_calibration import CorrectionContext
from lmpool_calibration.corrections import fit_sigmoid

context = CorrectionContext(
    target="binary-fixture", score_source="logit",
    protocol="fixture-protocol-v1", model="judge-v1",
)
artifact = fit_sigmoid([(-1.0, 0), (1.0, 1)], context)
Path("artifact.json").write_text(json.dumps(artifact.document()), encoding="utf-8")
```

Save `apply.yaml`. Declare the independently known context of the **new input**;
do not copy context from an artifact just to make compatibility pass. A changed
model, protocol, target, source, aggregation or numerical policy must fail.

<!-- doc-test: job=apply.yaml -->
```yaml
name: apply-frozen-correction
kind: judge_calibration_apply
pool: pool.yaml
state: {backend: sqlite, path: runs.db}
job:
  artifact: artifact.json
  context:
    target: binary-fixture
    score_source: logit
    protocol: fixture-protocol-v1
    model: judge-v1
  scores:
    - {id: new-score, value: 0.5}
```

For distribution methods use `distributions: [{id: new-item, value: [0.7, 0.3]}]`
instead. Class count/order must match the target/context; values must be finite,
bounded and sum to one. Compatibility is checked during local acceptance.
Only `artifact`, `context`, `scores` and `distributions` are accepted under `job`;
any other key fails before capture.

Save `apply.py` and run `uv run python apply.py`:

<!-- doc-test: script=apply.py -->
```python
import asyncio
import json
import sys
from lmpool_runs import RunService, load_job_spec

async def main():
    async with RunService.sqlite("runs.db") as service:
        submitted = await service.submit(load_job_spec("apply.yaml"))
        await service.advance(submitted.run_id)
        corrected = await service.result(submitted.run_id)
        assert corrected["scores"][0]["original"] == 0.5
        assert (await service.status(submitted.run_id)).cost == 0
        sys.stdout.write(json.dumps(corrected) + "\n")
        return corrected

if __name__ == "__main__":
    corrected = asyncio.run(main())
```

Output preserves `original: 0.5`, the corrected value, and artifact identity.
Both job kinds execute locally at zero provider cost and recover from captured
envelopes after source deletion.

## Execution and recovery reference

Both kinds require an online pool configuration and perform zero provider work
with zero provider cost. They execute through the offloaded local acceptance
validator. The job definition, sources and pool revision become an all-inline
workload envelope; recovery does not reread original files. Compiler-identity
mismatches fail explicitly. See the [helper guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/README.md)
for reference semantics, probability diagnostics, split-bound fitting and gates.
Durable evaluation currently produces the human-agreement report; probability
reports, fitting and regression decisions are separate helper APIs.

Reusable evaluation defaults belong under
`job_defaults.kinds.judge_calibration_evaluation.job` in `lmpool.yaml`:
`split`, `slices` and `resampling` are supported. Each job still supplies its
benchmark, evidence and optional expected `manifest`. There is no `job.evaluation`
wrapper. These local evaluation/application kinds accept no `job.request`;
place provider-request defaults under the kinds that perform provider work
rather than in common job defaults. See [workspace configuration](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/configuration.md).

## Graph inputs and expected evidence

Install both compiler plugins for an adjudication-to-evaluation graph. Download
[graph-benchmark.json](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/fixtures/graph-benchmark.json) beside
`pool.yaml`. It contains the one France case judged below. The evaluation's
selected split must match the graph's declared judging population; the two-case
first-result benchmark would also require judgments for Spain.
Its judging child makes provider calls when executed; validation alone makes none.
The file below is a validation-only fixture until you replace `judge-v1` in
`pool.yaml` with an available provider model/deployment and supply credentials.
The evaluation child remains local. The judging pool may be online or batch;
the evaluation/application pool must be online.

<!-- doc-test: file=graph.yaml -->
```yaml
name: judge-and-evaluate
kind: graph
jobs:
  judge:
    kind: adjudication
    pool: pool.yaml
    job:
      task: Choose the capital of France.
      candidates:
        - {id: answer-a, content: Paris, origin: {provider: fixture, model: origin-a}}
        - {id: answer-b, content: London, origin: {provider: fixture, model: origin-b}}
      judges: [{id: judge, model: local}]
  evaluate:
    kind: judge_calibration_evaluation
    pool: pool.yaml
    needs: [judge]
    inputs: {judging: {from: judge.result}}
    job: {benchmark: graph-benchmark.json, split: test, slices: [domain]}
```

Save the next independent script as `check_graph.py` and run
`uv run python check_graph.py`.
It compiles the graph locally and does not execute the placeholder judge.

<!-- doc-test: script=check_graph.py -->
```python
from lmpool_runs import load_job_spec
from lmpool_runs.compilers import default_compiler_registry

compiled_graph = default_compiler_registry().compile(load_job_spec("graph.yaml"))
assert compiled_graph.request.parts
```

The `judging` port captures full ballots, `expected_slots` and exclusions. The
materializer binds task/candidate receipts to benchmark cases and captures the
manifest with the child inputs. Missing eligible outcomes stay visible. Generic
runs contracts bind accepted upstream revisions/hashes; parent results expose
child IDs, while attempts and ballots stay on the children.

Application exposes a separate `inputs` port for an upstream compiler result
containing `context` and `scores`/`distributions` in the same shape as `job` above.
Declare the frozen artifact on the application node. Raw judging ballots are not
that input shape; an explicit adapter must provide the declared score source and
its independent context.

## Export one coherent evidence bundle

After a judging child runs, use its ID from `service.graph_node_runs(parent_id)`.
The public snapshot includes captured input/compiler identity, accepted part
revisions/hashes, actual unit identities, ballots, exclusions and child links.
All reads share one SQLite transaction. Retained units from selective reruns may
have historical generations when their accepted output associations remain valid.

```python
import asyncio
import json
from pathlib import Path
from lmpool_calibration import parse_benchmark
from lmpool_calibration.runs import calibration_evidence_bundle

benchmark_json = await asyncio.to_thread(
    Path("graph-benchmark.json").read_text, encoding="utf-8",
)
benchmark = parse_benchmark(json.loads(benchmark_json))
snapshot = await service.evidence_snapshot(judge_run_id)
bundle = await asyncio.to_thread(calibration_evidence_bundle, snapshot, benchmark)
await asyncio.to_thread(
    Path("evidence-bundle.json").write_text, json.dumps(bundle), encoding="utf-8",
)
```

This example needs an existing service and judge child ID. The adapter does no
additional store reads. Bundle keys `evidence` and `manifest` can be supplied to an
evaluation job as inline values. `lmpool ballots --json` is a ballot listing;
`lmpool export` is an operational run export. Neither supplies this coherent
calibration bundle and expected population on its own.

## Troubleshooting and next steps

| Symptom | Inspect | Next action |
|---|---|---|
| Unknown local job kind | Installed compiler plugins | Install this plugin in both submission and worker environments |
| Local acceptance rejects application | `failures RUN_ID` and independent input context | Use a compatible artifact/context; never derive the context from the artifact to force acceptance |
| Evaluation has missing/null coverage | Report denominators and captured benchmark/manifest | Supply declared expectations and matching evidence; keep unresolved/missing cases visible |

`judge-v1` in this walkthrough is a local fixture only. See
[run recovery](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/cli.md#6-troubleshooting-and-recovery) for worker,
lease and compatible compiler restoration. Original source files are not needed.

[Guide index](https://github.com/hosamsh/lmpool/blob/master/README.md) · [Next: worker lifecycle](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/guide.md)
