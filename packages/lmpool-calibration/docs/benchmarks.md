# Author a benchmark and bind saved evidence

Save the following complete script as `make_evidence.py` and run
`uv run python make_evidence.py`. It creates every file used by the first-result
commands. This recipe is self-contained. The judgments and
judge responses are hand-authored fixtures. Real workflows import human labels
and captured judge responses instead of generating these fixtures.

<!-- doc-test: script=make_evidence.py -->
```python
import json
from pathlib import Path

from lmpool_adjudication import (
    AdjudicationSpec, Candidate, Judge, ModelIdentity, PresentationOrder,
    ProbabilityContract, ballot_document, parse_ballot_evidence, prepare_adjudication,
)
from lmpool_calibration import (
    BenchmarkCase, EvidenceManifest, EvaluationSpec, HumanJudgment,
    ReferenceKind, ReferencePolicy, ReferenceSchema, Split, build_benchmark,
    evaluate_judgments, grouped_split,
)

fixtures = (
    ("france", "Choose the capital of France.", "Paris", "London"),
    ("spain", "Choose the capital of Spain.", "Madrid", "Paris"),
)
cases = tuple(
    BenchmarkCase.from_content(
        id=case_id, group_id=case_id, task=task,
        schema=ReferenceSchema(ReferenceKind.PAIRWISE),
        candidates={"answer-a": first, "answer-b": second},
        slices={"domain": "geography"},
    )
    for case_id, task, first, second in fixtures
)
benchmark = build_benchmark(
    id="capitals", version="1", cases=cases,
    judgments=tuple(
        HumanJudgment(case.id, rater, label="candidate_a")
        for case in cases for rater in ("human-1", "human-2")
    ),
    policy=ReferencePolicy(),
    splits=grouped_split({Split.TEST: tuple(case.group_id for case in cases)}, seed=7),
)
judge_identity = ModelIdentity("fixture", "judge-v1")
saved_documents = []
for case_id, task, first, second in fixtures:
    prepared = prepare_adjudication(AdjudicationSpec(
        task=task,
        candidates=(
            Candidate("answer-a", first, ModelIdentity("fixture", "origin-a")),
            Candidate("answer-b", second, ModelIdentity("fixture", "origin-b")),
        ),
        judges=(Judge("judge", "judge", judge_identity),),
        probability=ProbabilityContract(),
    ))
    for target in prepared.targets:
        ab = target.order is PresentationOrder.AB
        output = json.dumps({
            "verdict": "a" if ab else "b", "reason": "Fixture response",
            "probabilities": {"candidate_a": int(ab), "candidate_b": int(not ab), "tie": 0},
        })
        document = ballot_document(prepared.decode(
            target.id, output, actual_model_names=("judge-v1",),
        ))
        document["source_run_id"] = f"offline-fixture-{case_id}"
        saved_documents.append(document)
saved_ballots = tuple(parse_ballot_evidence(document) for document in saved_documents)
manifest = EvidenceManifest.for_judges(benchmark, {"judge": judge_identity})
report = evaluate_judgments(benchmark, saved_ballots, EvaluationSpec(
    split=Split.TEST, slices=("domain",), manifest=manifest,
))
assert report.judges[0].stable_agreement.value == 1
assert report.judges[0].eligible_coverage.value == 1

Path("benchmark.json").write_text(json.dumps(benchmark.document()))
Path("ballots.json").write_text(json.dumps(saved_documents))
Path("manifest.json").write_text(json.dumps(manifest.document()))

if __name__ == "__main__":
    import sys
    sys.stdout.write(json.dumps(report.document()) + "\n")
```

`ballot_document` supplies exact task, candidate and rubric receipts. Calibration
excludes evidence without a verifiable task receipt and rejects foreign schemas,
conflicting accepted exports, and exact split/guidance leakage. Presentation order
changes coordinates, not canonical labels. Actual model evidence and protocol,
execution, probability-contract and explicit `trial_id` identities stay visible;
incompatible AB/BA observations cannot make one stable decision.
Ballot IDs are local to their judging execution: preserve source run/trial and
accepted revision/hash identities when combining exports. The fixture supplies
explicit offline execution IDs; durable evidence bundles supply actual run IDs.

`ReferenceSchema` supports pairwise, boolean, nominal, ordinal and explicitly
numeric targets. Numeric targets require a scale. Default reference resolution
requires unanimous usable humans; disagreements and human vote ties remain
unresolved. Explicit majority, selected-rater and adjudicated policies are also
available. Parsing preserves unknown authored fields as deeply immutable metadata
and rejects serialized references that contradict their humans and policy.

## Interpret coverage separately from agreement

The primary pairwise unit is an eligible case/judge/trial with both orders.
Matching canonical AB/BA outcomes are stable; differing outcomes are unstable.
`stable_agreement` conditions on stable decisions with resolved human references.
`eligible_coverage` counts stable decisions over all eligible units, and
`stable_correct_fraction` counts verified stable successes over that same
population. Unresolved references remain visible and contribute no verified
success. Every metric carries its numerator and denominator.

<!-- doc-test: run -->
```python
import json
from pathlib import Path
from lmpool_adjudication import parse_ballot_evidence
from lmpool_calibration import (
    EvaluationSpec, evaluate_judgments, parse_benchmark, parse_evidence_manifest,
)
benchmark = parse_benchmark(json.loads(Path("benchmark.json").read_text()))
saved_ballots = tuple(parse_ballot_evidence(row) for row in json.loads(Path("ballots.json").read_text()))
manifest = parse_evidence_manifest(json.loads(Path("manifest.json").read_text()))
partial = evaluate_judgments(benchmark, saved_ballots[:2], EvaluationSpec(manifest=manifest))
assert partial.judges[0].stable_agreement.value == 1
assert partial.judges[0].eligible_coverage.value == 1 / 2
unknown = evaluate_judgments(benchmark, saved_ballots)
assert unknown.judges[0].eligible_coverage.value is None
```

| Evidence | Stable agreement | Eligible coverage | Interpretation |
|---|---|---|---|
| Both fixture cases | 2/2 = 100% | 2/2 = 100% | Full tiny fixture, no population claim |
| First fixture case only | 1/1 = 100% | 1/2 = 50% | High observed agreement with missing evidence |
| No expected manifest | Observed decisions only | null | Expected denominator unknown |

`EvidenceManifest.for_judges` explicitly declares all benchmark cases/orders
eligible. Author individual `ExpectedSlot` values for `recused` or `ineligible`
slots with reasons, and retain `missing`, `failed`, `excluded` or `recorded`
statuses. A manifest must cover every case in the selected split for each declared
judge/trial; dropping a difficult case within that scope fails validation. Never
infer the expected population from observed ballots. Reports retain entirely
missing judges and slice values.

`EvaluationSpec(resampling=ResamplingSpec(...))` requests seeded group-bootstrap
intervals. Reports retain per-case decisions/references and human-human overlap.
Repeated orders/trials do not become independent source groups. Small or
undefined statistics carry reasons; no fixed benchmark size guarantees precision.


[Back to calibration](../README.md).
