# Advanced calibration reference

The package root exposes the primary typed workflows. Import specialized tools
from their owning modules:

| Module | Values and operations |
|---|---|
| `corrections` | Exploratory `fit_sigmoid`, `fit_isotonic`, `fit_temperature`, `fit_monotone`, `identity_artifact`, `assert_disjoint`, evidence-preserving `parse_correction_context` |
| `metrics` | Agreement counts, kappa, weighted kappa, MAE and RMSE |
| `parsing` | Individual benchmark/case/schema/judgment/reference parsers |
| `splits` | Group integrity and guidance/split leakage assertions |
| `matching` | Receipt verification and canonical preferences |
| `manifest` | `ExpectedSlot`, `manifest_from_slots` and expected-population construction |
| `resolution` | Resolution methods/statuses, `ResolvedReference` and `resolve_reference` |
| `report` | `MetricValue`, per-judge, order and slice values |
| `probability` | `ProbabilityScore`, `ReliabilityBin`, pairwise/imported judge reports and canonical classes |
| `reference_evaluation` | `ReferenceJudgeReport`, per-case results and residual values |
| `uncertainty` | `grouped_interval` and resampling parsing |
| `plots` | Optional `reliability_diagram` |
| `configuration` | Explicit `configuration_descriptors()` registration |

For example:

```python
from lmpool_calibration.corrections import fit_sigmoid
from lmpool_calibration.metrics import weighted_kappa
from lmpool_calibration.configuration import configuration_descriptors
```

Numerical fitting primitives operate on exploratory observations. They do not
certify benchmark provenance or fit/selection/test separation. For that contract,
use `fit_correction` with benchmark-bound datasets.

## Configuration and evidence

`EvaluationSpec`, `ProbabilityEvalSpec`, `SelectionPolicy`, `CorrectionContext`,
`TemperatureFitOptions`, `ReferenceEvaluationSpec` and `RegressionPolicy` own their
strict `.from_mapping()`, `.document()` and `.schema()` contracts. Unknown
configuration keys fail. The durable plugin resolves file-backed inputs first,
then delegates evaluation settings to `EvaluationSpec.from_mapping`.

Evidence parsers preserve unknown fields in metadata; they serve a different
contract from strict configuration. In particular, use `parse_correction_context`
to preserve artifact/input evidence extensions, and `CorrectionContext.from_mapping`
for strict application configuration. Helpers do not read YAML/env implicitly.
See [configuration registration](configuration.md#pure-helpers).

## Updated result contracts

`evaluate_reference_evidence` returns `ReferenceEvaluationReport` and
`evaluate_imported_probabilities` returns `ImportedProbabilityReport`. Access typed
fields such as `report.judges[0].multiclass_brier.value`, or call `.document()` when
you need JSON-compatible data. Imported probability documents now use
`multiclass_brier`, `multiclass_log_loss`, `expected_calibration_error` and
`source_kinds`; coverage includes an explicit unknown flag and reason.

All evaluation reports expose `.summary()`. Summaries project existing results;
they never recompute statistics. Full pairwise agreement and probability document
formats are preserved, including the identities used by durable recovery.

[Back to calibration](../README.md).
