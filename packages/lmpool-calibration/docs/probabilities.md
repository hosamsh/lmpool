# Evaluate probability reliability

Download [benchmark.json](fixtures/benchmark.json),
[ballots.json](fixtures/ballots.json) and
[manifest.json](fixtures/manifest.json) into the current
directory. These are saved synthetic fixtures; evaluation makes no provider calls.

```bash
uv run lmpool calibration evaluate-probabilities benchmark.json ballots.json \
  --manifest manifest.json --summary
```

Omit `--summary` for reliability bins, per-order metrics and the full report.
Impossible true events produce an explicit `infinite` log-loss status. To choose
clipping explicitly, supply `--clipping-epsilon 0.001`; the report records it.

The equivalent complete Python script:

<!-- doc-test: script=probabilities.py -->
```python
import json
from pathlib import Path
from lmpool_adjudication import parse_ballot_evidence
from lmpool_calibration import (
    ClippingPolicy, ProbabilityEvalSpec, evaluate_probabilities,
    parse_benchmark, parse_evidence_manifest,
)

benchmark = parse_benchmark(json.loads(Path("benchmark.json").read_text()))
ballots = tuple(parse_ballot_evidence(row) for row in json.loads(Path("ballots.json").read_text()))
manifest = parse_evidence_manifest(json.loads(Path("manifest.json").read_text()))
report = evaluate_probabilities(benchmark, ballots, ProbabilityEvalSpec(
    clipping=ClippingPolicy("epsilon", 1e-3), manifest=manifest,
))
assert report.judges[0].multiclass_brier.value == 0
assert report.judges[0].multiclass_log_loss.status == "ok"
summary = report.summary()
audit = report.document()
```

Both views retain score status, observation counts, exclusions and clipping/binning
policy. Pairwise diagnostics weight observations per case/judge. AB/BA probabilities
map into benchmark candidate coordinates; a non-tie binary score conditions on
non-tie references and renormalizes the candidate pair explicitly. Scalar binary
Brier and summed multiclass Brier have different units. Neither a proper score nor
ECE alone establishes calibration. Probability summaries mark coverage unknown;
use the agreement report with an expected manifest for eligibility coverage.

## Import boolean or choice distributions

Imported predictions bind their input and schema receipts to a benchmark case.
This complete boolean fixture illustrates the separate imported-observation unit:

<!-- doc-test: script=imported.py -->
```python
from lmpool.decision.types import BooleanAnswer
from lmpool_calibration import (
    BenchmarkCase, HumanJudgment, ReferenceKind, ReferencePolicy, ReferenceSchema,
    Split, build_benchmark, evaluate_imported_probabilities, grouped_split,
    probability_evidence_from_boolean,
)

case = BenchmarkCase.from_content(
    id="one", group_id="one", task="Is Paris in France?",
    schema=ReferenceSchema(ReferenceKind.BOOLEAN),
)
benchmark = build_benchmark(
    id="boolean-fixture", version="1", cases=(case,),
    judgments=(HumanJudgment(case.id, "human", label="true"),),
    policy=ReferencePolicy(), splits=grouped_split({Split.TEST: ("one",)}, seed=0),
)
row = probability_evidence_from_boolean(
    case.id, "judge", BooleanAnswer(probability_true=0.8), case=case,
)
report = evaluate_imported_probabilities(benchmark, (row,))
assert report.judges[0].multiclass_brier.count == 1
assert report.coverage.value is None
summary = report.summary()
audit = report.document()
```

Use `probability_evidence_from_choice(..., case=case)` for choice answers with
complete distributions. Imported rows are unweighted observations scored in the
reference schema's declared class order. Their typed reports use the same
`multiclass_brier`, `multiclass_log_loss` and `expected_calibration_error` names as
pairwise diagnostics. Imported evaluation rejects any supplied manifest: pairwise
AB/BA slots do not define an imported-observation population. Coverage stays unknown.

For categorical, ordinal and numeric predictions, `JudgmentEvidence` and
`evaluate_reference_evidence` return `ReferenceEvaluationReport`: agreement and
kappa, ordinal weighted kappa, or MAE/RMSE and residuals. Set
`ReferenceEvaluationSpec(ordinal_weighting="quadratic")` to choose quadratic
weighting. The policy and its fingerprint are recorded. Summaries omit per-case
prediction/reference documents while retaining observation, usable, abstention and
unresolved-reference counts; the audit document retains all cases.

## Plot reliability

With the optional plots extra installed:

```python
from lmpool_calibration.plots import reliability_diagram
reliability_diagram(report.judges[0].reliability_bins, "reliability.png")
```

[Back to calibration](../README.md).
