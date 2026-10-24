# lmpool-adjudication[runs]

[Guide index](https://github.com/hosamsh/lmpool/blob/master/README.md) · [Setup](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md) · [Glossary](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md#terms)

Contents: [Run a comparison](#run-a-comparison) · [Recovery and tournaments](#recovery-and-tournaments) · [Durable candidate generation](#durable-candidate-generation) · [Captured judge panels](#captured-judge-panels) · [Stop after accepted results](#stop-after-accepted-results) · [Generate and judge in one graph](#generate-and-judge-in-one-graph) · [Troubleshooting and next steps](#troubleshooting-and-next-steps)

Install with `uv add lmpool-adjudication[runs]` to discover the `adjudication`,
`tournament`, and `candidate_generation` compilers through `lmpool.job_compilers`. The helper stays independent of
runs; this adapter owns durable integration.

## Run a comparison

Use the [fixed-candidate job](templates/job.yaml) and edit its
[pool](templates/pool.yaml). Candidates declare stable ids, content, and explicit
origin provider/model identities. Judges reference exact pool model names.
Copy both linked files as `job.yaml` and `pool.yaml` into your application
directory after `uv add "lmpool-adjudication[runs]" "lmpool-providers[openai]"`.
They use portable OpenAI
model IDs; the `different-origin-model` candidate origin is a synthetic fixture
identity and is never dispatched. Replace origins with actual provenance for
real data. Set `OPENAI_API_KEY` through [setup](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md) and verify
account limits/prices. Run these commands beside the files:

```bash
uv run lmpool validate job.yaml
uv run lmpool plan job.yaml
uv run lmpool run job.yaml --index .lmpool/run-index.db
uv run lmpool worker --state .lmpool/runs.db --index .lmpool/run-index.db --once
uv run lmpool result RUN_ID --state .lmpool/runs.db --index .lmpool/run-index.db
uv run lmpool ballots RUN_ID --state .lmpool/runs.db --index .lmpool/run-index.db
```

Replace `RUN_ID` with the ID printed by `run`. Validation/planning are local;
the worker sends live judgments. Keep it running without `--once` for work
requiring further sweeps. Standalone online/batch and graph jobs are supported.

Verdicts are validated before acceptance. Each ballot is recorded in the same
transaction as its accepted part output. Origin recusals are local accepted
work with zero provider calls, attempts, or cost. Recovery reconstructs the
manifest and judge identities from the captured envelope and pool revision.
Selective retry preserves accepted ballots and their provenance.

Request settings use `job.request: {max_output_tokens: 512}`; temperature and
preferences share the [request contract](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool/docs/configuration.md#pool-and-request-settings).
The old flat `job.max_output_tokens` is rejected. An omitted or cleared cap uses
512 for adjudication/tournaments, 1024 for generation. Judge and generator model
identity remains pinned; preferred names do not change that eligibility.
Batch jobs reject streaming and request/first-chunk deadlines.

For reusable workspace defaults, install the plugin and set
`job_defaults.kinds.<kind>.job`. Supported domain defaults are `probability` for
adjudication, `probability` / `rounds` / `seed` for tournaments, and
`samples_per_prompt` / `instructions` for candidate generation. For example:

```yaml
job_defaults:
  kinds:
    adjudication:
      job:
        request: {max_output_tokens: 512}
    candidate_generation:
      job:
        request: {max_output_tokens: 1024}
        samples_per_prompt: 2
```

Add this mapping to `lmpool.yaml`, then pass `--config lmpool.yaml` to job
commands, or use [configured Python loading](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/configuration.md#create-and-use-a-workspace).
Explicit job fields win. Graph child pools/defaults freeze when the parent is
accepted; later workspace edits do not change those children. Generated response
schemas remain owned by each compiler.

The result projection includes raw judgments, per-pair coverage, missing ballot
ids, abstentions, exact score fractions, and order disagreements. `ballots`
also exposes both candidate origins, configured judge identity, and actual
response model identifiers in each row's payload. Recusal means missing
evidence; it never becomes a negative vote.

## Recovery and tournaments

Provider batch jobs use the existing durable per-part snapshots: eligible
generation/judgment slots create provider batches; local recusals create none.
Pending recovery reattaches refs/submission keys. Accepted work units retain
actual model/provider/usage for generation lineage, while attempts name the
configured pool model. Selective retry preserves accepted evidence and adaptive
round dependencies. Reruns cannot change execution kind or model identities.
Early stopping remains online-only. 
Use `kind: tournament` with the same candidate/judge inputs and optional
`rounds` and `seed` fields for adaptive rounds. The
[tournament job](templates/tournament.yaml) compares four fixed candidates in
three score-based rounds. See the [helper scoring rules](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-adjudication/README.md)
for the 16-candidate pairing bound, byes, ties, and unresolved evidence.

Every ballot slot is declared at submission. The next round's pairings are
rebuilt from accepted previous outputs; dependency materialization supplies
the exact judge prompt, validator, and ballot extractor, or a zero-call
origin recusal. Failed previous ballots block later rounds until selective
retry. Retrying an earlier selected ballot invalidates dependent later rounds.
Recovery uses only the captured job envelope and recorded pool revision.

Planning uses each judge's largest possible eligible pair for deferred slots;
this gives a conservative cost forecast. Guaranteed recusals are excluded.
Every materialized request is planned again before dispatch. Results expose
standings, tied leaders, a winner when evidence permits, round pairings,
rematches, byes, coverage, and every raw ballot. Online/batch pools and durable
graph child composition are supported, including adaptive rounds.

`RunService.result(run_id, part=ballot_id)` (or `lmpool result RUN_ID --part BALLOT_ID`)
returns that ballot's accepted durable evidence, including its later-round
pairing and actual model provenance.

## Durable candidate generation

Use `kind: candidate_generation` to expand frozen prompts and exact pool model
names into independently accepted sample slots:

```yaml
name: policy-answers
kind: candidate_generation
pool: pool.yaml
job:
  prompts:
    - id: returns
      content: Explain the supplied fictional return policy.
  generators:
    - id: drafts
      model: origin
  samples_per_prompt: 2
  request: {max_output_tokens: 512}
```

`instructions` defaults to `Answer the supplied prompt.` Unknown job, prompt
and generator fields are preserved as metadata. Every slot is unsplittable and
hard-pinned; generator failure cannot send the work to another model. Model
identities cannot change during rerun; capacity/pricing revisions may change.
Online/batch jobs support standalone execution and durable graph child composition.

`RunService.result(run_id)` projects accepted candidates, full slot coverage,
missing ids and failures using the recorded manifest and accepted work-unit
evidence. It retains actual response versions, frozen prompt/instructions,
configured origin, sample index, definition/content fingerprints, source run
and output revision. A selected-part result returns that candidate document.
Source-free recovery and selective retry retain accepted output revisions and
attempt ids. Fully failed runs remain inspectable through status/parts/failures.

Use `candidates_from_generation_result(result, prompt_id)` from the helper to
require complete generation coverage and obtain normal `Candidate` values.
Capture those candidates inline in a new adjudication/tournament definition;
the derived job owns an immutable copy of their answers and lineage. 
## Captured judge panels

Both `adjudication` and `tournament` accept `job.panel` as an inline mapping
or a YAML/JSON file reference:

```yaml
job:
  panel: panel.yaml
  # task, candidates and judges use the existing job fields
```

```yaml
# panel.yaml
id: support-review
version: "1"
system_prompt: Review answers using only the supplied policy.
rubric: Prefer accurate, complete answers; penalize invented conditions.
calibration_examples:
  - id: receipt-example
    task: The policy requires a receipt. Which answer follows it?
    candidate_a: Include your receipt.
    candidate_b: No receipt is needed.
    verdict: a
    reason: Only A follows the requirement.
```

References are confined to the job directory. Submission resolves and validates
the complete protocol before accepting a run; paths remain provenance only.
Unknown panel/example fields are frozen metadata. Recovery reads the captured
definition and recorded pool revision, so edits or deletion of source files
cannot change an accepted job. Preview resolves references under the same rules.

Each raw ballot and result exposes `panel_identity` with id, version and the
complete definition's content fingerprint. Result projection checks stored
ballot identity against the captured protocol. Selective retry retains that
evidence; editing a protocol requires a new submission. Panel jobs forbid
nonempty per-judge `instructions`, keeping the shared standard fixed.

This protocol is part of the optional adjudication helper. The independent
core runs `kind: panel` rater job retains its own contract.

## Stop after accepted results

Independent standalone online `adjudication` and `candidate_generation` jobs
accept a top-level execution policy:

```yaml
execution:
  stop_after_accepted: 2
  max_parallel_parts: 1
```

The positive target counts accepted eligible logical provider parts. Local
origin recusals consume no quota. A validated abstention is an accepted
judgment and does count; this does not guarantee two answered votes. The
target cannot exceed the number of eligible parts. Unknown execution fields
are frozen and captured. In Python use `lmpool_runs.ExecutionSpec`.

Local work settles first; eligible work follows captured manifest order.
Each wave has at most the remaining quota and configured parallelism, and
dispatched work settles before another wave starts. There is no quota
overshoot. Failures are still failures; reaching a quota does not erase them.
Adaptive tournaments, graphs, dependencies, splitting and provider batch
reject the stopping target before submission in this bounded implementation.
Preview conservatively forecasts the full manifest, so the quota is not a
cost or time budget.

Remaining runnable parts become `excluded`, with no output, ballot or
candidate invented for them. `RunService.exclusions`, `acceptance`,
`progress` and result projections expose the decision and coverage;
`uv run lmpool exclusions RUN_ID --json` reads its accepted-output proofs.
Exclusions are terminal for execution progress without success credit, and
remaining cost forecasts omit excluded units. Partial generation results
keep `complete: false`; full-grid candidate export still fails explicitly.
Pairwise results distinguish `excluded_ballot_ids` and
`unresolved_ballot_ids` within `missing_ballot_ids`.

Recovery uses captured policy and accepted state. Failed-only and selected
accepted-part reruns retain exclusions and their original decision generation.
Selecting an excluded part explicitly fails: use rerun-all or a new job.
Rerun-all resets decisions and executes the same quota again.

## Generate and judge in one graph

`candidate_generation`, `adjudication` and `tournament` compose as online/batch
graph nodes backed by ordinary durable child runs. Those children retain
local recusals, multipart checkpoints, adaptive rounds and raw ballots.
`RunService.graph_node_runs(parent_id)` exposes historical associations;
the parent result exposes each child id and projected output. Use normal
run APIs on the child to inspect attempts, candidates and ballots.

Declare `needs: [drafts]`, `inputs.generation.from: drafts.result`, and
`job.generation_prompt: PROMPT_ID` on a judging node. The full typed
generation result must cover its complete frozen grid; selected candidates
retain the original generation child id and actual origin lineage. Add
static handwritten controls in `job.candidates`, or use enough generated
slots for comparison. Candidate origins remain hidden from judging prompts.
Node input protocols/pools/compiler identities are captured at submission.

Child creation and parent association are one fenced transaction. Failed-only
parent retry reuses failed children and accepted checkpoints; selected/all
reruns create fresh children for reset nodes, including descendants. Historical
children remain inspectable. Parent cost accounts for child deltas once,
without inventing parent provider attempts. Graph execution controls remain
unsupported.

## Troubleshooting and next steps

| Symptom | Inspect | Next action |
|---|---|---|
| Unknown judging/generation job kind | Compiler plugins in submission and worker environments | Install `lmpool-adjudication[runs]` in both |
| Graph parent has no ballots | Child IDs from `graph RUN_ID` | Inspect `ballots`/`attempts` on the judging child; parent output exposes associations |
| Failed or excluded judgments | Child `failures`, `exclusions` and accepted ballots | Failed-only reruns retain accepted ballots/exclusions; rerun-all resets exclusion decisions |

See [run recovery](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/cli.md#6-troubleshooting-and-recovery) for pending
batch worker restart and compiler restoration from captured state.

[Guide index](https://github.com/hosamsh/lmpool/blob/master/README.md) · [Next: lmpool-adjudication](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-adjudication/docs/analysis.md)
