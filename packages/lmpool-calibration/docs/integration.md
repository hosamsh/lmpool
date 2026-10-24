# Calibration integration and evidence

This reference covers the optional calibration compilers and their evidence boundary. Start with [calibration](../README.md) or [durable calibration](runs.md).

## Calibration integration and coherent evidence

Human-reference calibration lives in `lmpool-calibration`, with optional `.runs` integration. The
[calibration helper](../README.md) owns
immutable benchmarks, reference resolution, expected manifests, measurements,
split-bound fitting and pure compatibility-validated application. Neutral
`BallotEvidence`, content receipts, expected judging slots and the opt-in
probability response contract stay in `lmpool-adjudication`; descriptive analysis
consumes that same parser without owning calibration logic. Core, runs and other
optional implementations do not import either calibration implementation.

The [durable calibration plugin](runs.md)
registers local evaluation/application compilers through `lmpool.job_compilers`.
It uses `CompiledJob.local_outputs` and offloaded validators, with no provider
requests or database tables. Both compiler kinds require online pools. Graph
materializers capture upstream accepted inputs through generic runs contracts:
evaluation binds full ballots/expected slots/exclusions, while application binds
scores/distributions and independent input context. Never use the artifact's
context as evidence of application compatibility. Recovery uses the captured
envelope and compiler identity.

Calibration's
`calibration_evidence_bundle` adapts the coherent snapshot returned by
`RunService.evidence_snapshot` with no additional reads
or SQL. An operational export or several independently awaited service queries
does not provide that guarantee.

The [coherent snapshot contract](../../lmpool-runs/docs/integration.md#coherent-evidence-snapshots) belongs to runs.
