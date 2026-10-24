# Fit and apply a correction

Use `CalibrationDataset` and `fit_correction` to bind fitting and method selection
to benchmark splits. Keep related cases in one group before assigning FITTING,
SELECTION and TEST. Exact leakage ignores candidate names/order; near duplicates
remain a curation limitation. The small synthetic fixture below illustrates API
use, not a sufficient real-world benchmark size.

<!-- doc-test: run -->
```python
from lmpool_calibration import (
    BenchmarkCase, CalibrationDataset, CorrectionContext, CorrectionMethod, HumanJudgment,
    ReferenceKind, ReferencePolicy, ReferenceSchema, SelectionPolicy, Split,
    build_benchmark, grouped_split,
    apply_scalar, fit_correction, parse_artifact,
)

schema = ReferenceSchema(ReferenceKind.BOOLEAN)
assignments = {
    Split.FITTING: ("fit-0", "fit-1"),
    Split.SELECTION: ("select-0", "select-1"),
    Split.TEST: ("test-0", "test-1"),
}
fit_cases = tuple(
    BenchmarkCase.from_content(id=case_id, group_id=case_id, schema=schema,
                               task=f"Synthetic independent fixture {case_id}")
    for ids in assignments.values() for case_id in ids
)
fit_benchmark = build_benchmark(
    id="boolean-fixture", version="1", cases=fit_cases,
    judgments=tuple(HumanJudgment(case.id, "human", label="true" if case.id.endswith("1") else "false")
                    for case in fit_cases),
    policy=ReferencePolicy(), splits=grouped_split(assignments, seed=7),
)
context = CorrectionContext.from_schema(
    schema, score_source="p_true",
    protocol="fixture-protocol-v1", model="judge-v1",
)
artifact = fit_correction(
    fit_benchmark,
    CalibrationDataset.from_benchmark(fit_benchmark, Split.FITTING, {"fit-0": 0.1, "fit-1": 0.9}),
    context, SelectionPolicy((CorrectionMethod.IDENTITY, CorrectionMethod.ISOTONIC)),
    selection=CalibrationDataset.from_benchmark(fit_benchmark, Split.SELECTION,
                                 {"select-0": 0.2, "select-1": 0.8}),
)
restored = parse_artifact(artifact.document())
originals = (0.3, 0.7)  # held-out test-0 and test-1, read only after freezing the artifact
# Independently describe the new input's schema, source, protocol and model.
application_context = CorrectionContext.from_schema(
    schema, score_source="p_true", protocol="fixture-protocol-v1", model="judge-v1",
)
corrected = tuple(apply_scalar(restored, value, application_context) for value in originals)
assert originals == (0.3, 0.7)
assert all(0 <= value <= 1 for value in corrected)
assert restored.selection_fingerprint is not None
```

The context target is the full reference-schema fingerprint, including class order
or numeric scale. Artifacts capture benchmark, fit, selection, group and policy
identities and serialize as versioned JSON with an integrity fingerprint.
Application checks the input's independent protocol/model/target/score-source/
aggregation/numerical context. An unknown actual model version prevents strict
model certification. Keep corrected values beside originals; application does not
rewrite raw ballots or tournament standings.

Supported methods are identity, binary sigmoid, binary isotonic, multiclass
temperature and numeric monotone correction. Low-level `fit_*` functions in
`lmpool_calibration.corrections` are exploratory numerical primitives and do not certify split provenance. A correction
need not improve held-out performance. Numeric monotone fitting requires a
numeric reference scale; malformed distributions fail before scoring or fitting.

Multiclass temperature fitting accepts `TemperatureFitOptions` as the
`temperature=` argument to `fit_correction`. `logit_clip` defaults to `0.0001`
and must be finite in `[0, 0.5)`; `bounds` defaults to `(0.05, 50.0)` and must be
two strictly increasing positive finite numbers. These choices are recorded in
the fitted artifact. They control probability fitting, independently of an LLM
request's sampling temperature.

For ordinal evidence, `ReferenceEvaluationSpec(ordinal_weighting="quadratic")`
passed as `spec=` to `evaluate_reference_evidence` selects quadratic rather than
the default linear weighting. The report and policy fingerprint retain the
choice.

Helpers take typed options explicitly; they do not read `lmpool.yaml`, dotenv or
`LMPOOL__...` themselves. An application using runs can import `configuration_descriptors` from
`lmpool_calibration.configuration`, register them, resolve `helpers.calibration` and pass
`resolved.options` to the helper. See the [configuration example](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/docs/configuration.md#pure-helpers)
for registration, supported sections and environment paths. The durable evaluation
compiler contributes these descriptors when installed.


[Back to calibration](../README.md).
