# lmpool-calibration

Measure saved judge evidence against immutable human references, fit portable
corrections on independent splits, and apply them with explicit compatibility
checks. Evaluation and fitting run locally, with no providers or database.

## Install

```bash
uv add lmpool-calibration
uv add 'lmpool-calibration[plots]'  # optional plotting
```

Python 3.11 or newer is required. In this workspace run `uv sync` and prefix
commands with `uv run`. See [setup](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md) for application setup.

## First result from saved evidence

Download [benchmark.json](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/fixtures/benchmark.json),
[ballots.json](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/fixtures/ballots.json) and
[manifest.json](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/fixtures/manifest.json) into your application directory.

```bash
uv run lmpool calibration evaluate benchmark.json ballots.json --split test \
  --manifest manifest.json --summary
```

The fixture reports agreement **2/2 = 1.0** and coverage **2/2 = 1.0**.
A missing case can leave agreement at **1/1 = 1.0** while coverage falls to
**1/2 = 0.5**. Without an expected manifest, coverage is explicitly unknown.
The summary retains numerators, denominators, exclusions and undefined reasons.
This tiny fixture demonstrates interpretation; it cannot establish judge quality.

Omit `--summary` to export the full audit document:

```bash
uv run lmpool calibration evaluate benchmark.json ballots.json --split test \
  --manifest manifest.json --output report.json
```

The same workflow in Python:

<!-- doc-test: script=evaluate.py -->
```python
import json
from pathlib import Path
from lmpool_adjudication import parse_ballot_evidence
from lmpool_calibration import (
    EvaluationSpec, Split, evaluate_judgments, parse_benchmark, parse_evidence_manifest,
)

benchmark = parse_benchmark(json.loads(Path("benchmark.json").read_text()))
evidence = tuple(parse_ballot_evidence(row) for row in json.loads(Path("ballots.json").read_text()))
manifest = parse_evidence_manifest(json.loads(Path("manifest.json").read_text()))
report = evaluate_judgments(benchmark, evidence, EvaluationSpec(split=Split.TEST, manifest=manifest))
assert report.judges[0].stable_agreement.value == 1
assert report.judges[0].eligible_coverage.value == 1
summary = report.summary()
audit = report.document()
```

## Choose a workflow

Each recipe is independent; no fragments need to be appended across guides.

| Workflow | Recipe |
|---|---|
| Create human references, grouped splits and receipt-bound evidence | [Benchmark authoring](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/benchmarks.md) |
| Evaluate probability scores, reliability and imported decisions | [Probability evaluation](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/probabilities.md) |
| Fit on permitted splits, select and apply a frozen correction | [Fitting and application](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/fitting.md) |
| Compare frozen protocols and enforce coverage/support gates | [Regression](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/regression.md) |
| Use numerical primitives, parsers, plotting or config registration | [Advanced reference](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/reference.md) |

## Primary Python API

Start with `build_benchmark`, `evaluate_judgments`, `evaluate_probabilities`,
`fit_correction`, `apply_scalar` and `apply_distribution`. For non-pairwise
references use `evaluate_reference_evidence`; for imported class distributions
use `evaluate_imported_probabilities`. Every evaluation returns a typed report
with `.summary()` for a compact view and `.document()` for audit/export.

`CorrectionContext.from_schema(schema, score_source=..., protocol=..., model=...)`
derives the schema fingerprint while keeping the other input identities explicit.
`CalibrationDataset.from_benchmark(benchmark, split, inputs)` binds scores and
validates split membership. Fitting still enforces independent fitting/selection/test
groups. Construct application context from the new input's known schema and
identities; copying it from the artifact would defeat compatibility checking.

The root module focuses on these typed workflows. Numerical primitives, detailed
report values and specialized parsers are available through the modules listed in
the [advanced reference](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/reference.md).

## Durable jobs and troubleshooting

Use [calibration-runs](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/runs.md) for
captured, recoverable local jobs and graph integration. Use
[adjudication-analysis](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-adjudication/docs/analysis.md) for descriptive
judge/order rates without human references.

Missing receipts, conflicting evidence, incompatible artifacts and group leakage
fail explicitly. Human disagreement stays unresolved, and unknown coverage stays
unknown. Original evidence is preserved when corrections are applied.

[Documentation index](https://github.com/hosamsh/lmpool/blob/master/README.md) · [File CLI](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/cli.md) · [Configuration](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/configuration.md) · [Integration and evidence](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/integration.md)

## Working with human references

For judge calibration, begin with the helper's executable offline walkthrough:
bind human references to exact task/candidate content, declare the expected
case/judge/order manifest, and inspect agreement alongside coverage. Strict
regression gates need those expectations; observed ballots alone cannot establish
coverage. Fit corrections only on declared fitting/selection splits and keep the
test split held out. Add the durable plugin to capture reports or apply artifacts
with an independent input context. Its local jobs make no provider calls; a
judging child in a graph does provider work when executed.
