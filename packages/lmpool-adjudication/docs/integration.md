# Adjudication integration

This reference describes the optional judging/generation compilers and analysis contracts. Start with the [helper](../README.md) or [durable judging guide](runs.md).

## Optional adjudication integration

Optional adjudication follows the same helper/integration split as annotation.
See [pairwise and tournament helper usage](../README.md) and the
[durable compiler](runs.md). Judges use hard
per-part `requirements.allowed_model_names`, which filters admission and
failover candidates. Preferences continue to rank eligible models only.
`CompiledJob.local_outputs` represents deterministic accepted work without
provider calls; those outputs participate in semantic identity, validation,
durable acceptance, progress, and recovery. Result projection hooks can consume
the restored compiled manifest and durable ballots. Adjudication reruns may
change capacity/pricing but cannot replace judge identities within one run.

Candidate generation uses ordinary unsplittable completion parts with the same
hard eligibility constraint. The optional `candidate_generation` compiler
uses generic `RunResult.parts` and `RunResult.work_units` context to project
accepted output revisions and actual response versions; it adds no database
schema and writes no judgment ballots. Slot, prompt and content fingerprints
bind accepted candidates to their frozen generation definition. Subsequent
judging jobs capture candidate documents inline and restore independently.

Versioned `JudgePanel` protocols live in the optional adjudication helper.
Their typed system prompt, rubric, calibration examples and metadata are deeply
frozen and fingerprinted. Pairwise/tournament compilers resolve `job.panel`
inline or through confined YAML/JSON sources before submission. Complete
content travels in the workload envelope; source paths are provenance only.
All judges share the same protocol, and per-judge instruction overrides fail.
Ballot payloads and contextual result projections carry and validate panel
identity, including locally recused and selectively retained work. No core
imports or schema changes are needed; the independent built-in `panel` rater
job keeps its existing contract.

Adaptive tournament rounds use predeclared ballot slots and accepted dependency
outputs. `dependency_materializer` may return a plain `Part` or a
`MaterializedPart` from `lmpool_runs.compilers`, containing the resolved part,
validator, ballot extractor, and optional local output. Its recorded
`dependency_materializer_id` covers these contracts; callbacks are rebuilt on
recovery. Preparation runs off the event loop and cannot change the part id.
The optional `project_compiled_part_result(compiled, result, part_id)` hook
projects a selected part without reconstructing a whole domain result from
filtered outputs. Tournament part queries expose the accepted durable ballot.

## Descriptive analysis

Descriptive analysis is a separate optional consumer:
`lmpool_adjudication.analysis.parse_ballot(document, case_id=...)` accepts a
public raw ballot payload, and `analyze_ballots` returns immutable reports.
It imports only public core/helper values, retaining unknown evidence fields.
Panels, original candidate ordering and configured judge identities bind
comparison groups. Every rate has an explicit answered/decisive/matched
denominator. Analysis owns no provider execution, SQL, run lifecycle or CLI
business logic. See its [metric contract](analysis.md).
