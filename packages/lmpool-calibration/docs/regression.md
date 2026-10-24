# Gate a frozen protocol comparison

Quality deltas use cases both protocols decided with resolved references.
Coverage/support gates use the declared population, retaining missing slice
values. Each protocol supplies its own expected manifest.

Download [benchmark.json](fixtures/benchmark.json),
[ballots.json](fixtures/ballots.json) and
[manifest.json](fixtures/manifest.json) into the current directory.
This complete script evaluates the fixture independently of the other recipes.

<!-- doc-test: script=regression.py -->
```python
import json
from pathlib import Path
from lmpool_adjudication import parse_ballot_evidence
from lmpool_calibration import parse_benchmark, parse_evidence_manifest

benchmark = parse_benchmark(json.loads(Path("benchmark.json").read_text()))
saved_ballots = tuple(parse_ballot_evidence(row) for row in json.loads(Path("ballots.json").read_text()))
manifest = parse_evidence_manifest(json.loads(Path("manifest.json").read_text()))
from lmpool_calibration import (
    RegressionOutcome, RegressionPolicy, ResamplingSpec, TestAccessManifest,
    evaluate_regression, regression_comparison,
)

policy = RegressionPolicy(require_slices=("domain",), min_groups=2, require_interval=True)
comparison = regression_comparison(
    benchmark, saved_ballots, saved_ballots, slices=("domain",),
    baseline_manifest=manifest, candidate_manifest=manifest,
    resampling=ResamplingSpec(seed=7, samples=200),
    test_access=TestAccessManifest(benchmark.fingerprint, access_count=1),
)
assert evaluate_regression(policy, comparison).outcome is RegressionOutcome.PASS
missing = regression_comparison(
    benchmark, saved_ballots, saved_ballots[:2], slices=("domain",),
    baseline_manifest=manifest, candidate_manifest=manifest,
    resampling=ResamplingSpec(seed=7, samples=200),
)
missing_decision = evaluate_regression(policy, missing)
assert missing_decision.outcome is RegressionOutcome.INSUFFICIENT
assert "insufficient_coverage" in missing_decision.reasons
```

The first comparison deliberately uses unchanged evidence as its baseline sanity
check. Real comparisons use separately captured protocols. Policies declare
coverage, matched case, class, group, slice, tolerance/direction and optional
interval requirements. Missing expectations or required support cannot certify a
pass. `TestAccessManifest` records a caller-managed access count/purpose; repeated
access marks results exploratory. The library has no hidden test-access counter.


[Back to calibration](../README.md).
