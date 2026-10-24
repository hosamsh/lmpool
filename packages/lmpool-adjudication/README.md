# lmpool-adjudication

[Guide index](https://github.com/hosamsh/lmpool/blob/master/README.md) · [Setup](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md) · [Glossary](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md#terms)

See [integration contracts](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-adjudication/docs/integration.md)
for compiler, candidate lineage, panel and analysis integration.

Contents: [Install and compare two answers](#install-and-compare-two-answers) · [Results, scoring and tournaments](#results-scoring-and-tournaments) · [Reusable judge panels](#reusable-judge-panels) · [Generate candidates with lineage](#generate-candidates-with-lineage) · [Troubleshooting and next steps](#troubleshooting-and-next-steps)

Compare fixed candidate answers with independent judges. Every unordered pair
is judged in both presentation orders; candidate origin models recuse locally.
Raw verdicts, reasons, recusals, missing evidence, and order disagreement remain
visible. This optional helper depends only on `lmpool`.

## Install and compare two answers

Follow [shared setup](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md), then install:

```bash
uv add lmpool-adjudication
```

Save `pool.yaml` from the [online guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool/docs/guide.md#1-install-and-configure-a-pool)
in your application directory. Its `primary` alias targets `openai/gpt-4o-mini`,
matching the judge below. Save `compare.py` beside it. The candidate origins
describe two different models; replace them with the true origins of your own
answers. Run `uv run python compare.py` with `OPENAI_API_KEY` for two live
judgments, one per presentation order.

<!-- doc-test: script=compare.py -->
```python
import asyncio
import sys
from lmpool import load_pool
from lmpool_adjudication import AdjudicationSpec, Candidate, Judge, ModelIdentity, adjudicate

spec = AdjudicationSpec(
    task="Which answer correctly names the capital of France?",
    candidates=(
        Candidate("answer-1", "Paris", ModelIdentity("openai", "gpt-4o")),
        Candidate("answer-2", "London", ModelIdentity("openai", "gpt-4.1")),
    ),
    judges=(Judge("reviewer", "primary", ModelIdentity("openai", "gpt-4o-mini")),),
)
async def main():
    async with load_pool("pool.yaml") as pool:
        result = await adjudicate(pool, spec)
    pair = result.pairs[0]
    sys.stdout.write(f"winner={pair.winner}; answered={pair.answered_ballots}; "
                     f"recused={pair.recused_ballots}\n")
    return result

if __name__ == "__main__":
    result = asyncio.run(main())
```

Representative output: `winner=answer-1; answered=2; recused=0`. Judgments vary;
a tie or insufficient evidence gives no winner. Change candidates and the task
together, and keep judge aliases/identities consistent with your pool.
Later blocks are extension fragments for the same async application; they name
their additional required pool models. For a fully offline first result, run
the linked deterministic examples from the repository root below.

## Results, scoring and tournaments

`adjudicate` uses public `pool.models` and `pool.complete(..., validate_result=...)`.
Hard `requirements.allowed_model_names` pins each ballot to its judge; another
model cannot silently replace that judge after failure. Distinct pool aliases
for the same provider/model are rejected as duplicate judges.

Origin recusal compares the declared provider/model identity exactly. Use a
consistent identity for aliases of the same origin model; the helper cannot
infer equivalence between arbitrary deployment names. Actual response model
versions may differ from configured aliases.

For inspecting saved judgments without calls, use `prepare_adjudication`,
`PairwiseBallot`, and `aggregate_adjudication`. The prepared full request includes
local recusal parts for the durable adapter; use `adjudicate` to execute it.

`score_a` is an exact fraction over answered eligible ballots. Wins count as
one, losses zero, and ties one half. Abstentions, recusals, and missing ballots
are excluded from the denominator and reported separately. A partially observed
judge receives weight proportional to answered ballots. Ties and no evidence
produce no winner. This slice produces per-pair comparisons, not a global
tournament champion or calibrated confidence.

For adaptive fixed-candidate tournaments, wrap the same spec in
`TournamentSpec(spec, rounds=3, seed=37)` and call
`await adjudicate_tournament(pool, tournament_spec)`. For saved ballots, use
`plan_tournament_round`, `prepare_tournament_round`, and `aggregate_tournament`.

Pairing uses an exact search bounded to **16 candidates**. It minimizes
rematches first, then score distance, with stable seeded ordering for ties.
If avoiding every rematch is impossible, each repeated pair is flagged.
Odd-sized rounds assign a visible bye to a candidate with the fewest prior
byes; among those candidates, prefer fewer rematches and a lower score.
Default rounds are candidate count minus one; the maximum is count minus one
for even counts and count for odd counts.

Each answered match contributes one total point, split by its normalized
ballot score. A tie gives each side one half. A bye adds one point and is
reported separately. Abstained or wholly recused matches award no points and
remain unresolved. Missing ballots prevent the next round from pairing.
Standings retain evidence counts, unresolved matches, byes, all ballots, and
order disagreement. Tied leaders stay tied; a final winner requires all rounds
and ballots to settle and every match to have judging evidence. These are
documented score-based pairing rules rather than an official chess pairing
system.

## Reusable judge panels

Attach a `JudgePanel` to `AdjudicationSpec(panel=...)` to share one fixed
system prompt, rubric and calibration conversation across every judge and
both presentation orders. A `TournamentSpec` carries the same panel through
every adaptive round.

```python
from lmpool_adjudication import CalibrationExample, JudgePanel, Verdict

panel = JudgePanel(
    id="answer-review",
    version="1",
    system_prompt="Review answers using only the supplied evidence.",
    rubric="Prefer accurate, complete answers; penalize invented claims.",
    calibration_examples=(
        CalibrationExample("arithmetic", "What is 2+2?", "4", "5", Verdict.A, "4 is correct."),
    ),
)
# Pass panel=panel when constructing the adjudication specification.
```

The panel defines the protocol; `spec.judges` still chooses exact models.
Nonempty per-judge `instructions` conflict with a shared panel and fail
explicitly. The declared system prompt is preserved verbatim; a separate
fixed message supplies the rubric, untrusted-answer rule and JSON verdict
contract. Calibration examples become shared user/assistant messages.
Panel/example ids, candidate ids, origin identities and metadata stay outside
provider prompts.

Panel/version strings must be non-blank; calibration ids must be unique and
verdicts use the closed `Verdict` enum. Values and metadata are deeply frozen.
`parse_judge_panel(mapping)` preserves unknown fields as metadata.
`panel.document()` exports the complete definition; `panel.identity` contains
id, version and a SHA-256 fingerprint of that definition, including metadata.
Editing content under the same version changes the fingerprint. Ballot targets
and `ballot_document` retain this identity; foreign-protocol ballots cannot be
aggregated into the current manifest.

Calibration examples supply few-shot guidance; they do not train models or
produce a calibration score. See the [durable runs guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-adjudication/docs/runs.md#captured-judge-panels)
for captured file-based protocols and recovery.

To measure agreement against human references, use the optional
[calibration helper](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/README.md). Its benchmarks
bind exact task/candidate content and declared schemas. `ballot_document` retains
task, candidate and rubric receipts plus captured guidance receipts; use the
shared `parse_ballot_evidence` parser for saved documents. Calibration excludes
unverifiable tasks and checks captured guidance for exact held-out overlap.
`ProbabilityContract` is opt-in on `AdjudicationSpec`: its A/B/tie distribution is
in presentation coordinates, validated during acceptance without renormalizing.
`ballot_document` records the contract identity and its full
`probability_contract_document`; `parse_ballot_evidence` binds the two and
re-validates the distribution under that declared tolerance. Contract settings
parse strictly (`ProbabilityContract.from_document`): unknown keys and versions
other than the implemented `pairwise-probability-1` fail.
Verdict-only judging remains the default. Durable probability capture and
calibration graph usage are described in the linked package guides.

## Generate candidates with lineage

This async-context extension requires a pool containing an `origin` model with
the declared `azure_openai/gpt-5.4-1` identity; `gpt-5.4-1` is an account-specific
deployment placeholder here. Configure it before making live calls.
Use `GenerationSpec` to declare a prompt/model/sample grid. Each sample is a
normal unsplittable completion part, pinned to its configured generator model.

```python
from lmpool_adjudication import (
    GenerationPrompt, GenerationSpec, Generator, ModelIdentity, generate_candidates,
)

generation = GenerationSpec(
    prompts=(GenerationPrompt("returns", "Explain the supplied return policy."),),
    generators=(Generator("drafts", "origin", ModelIdentity("azure_openai", "gpt-5.4-1")),),
    samples_per_prompt=2,
    max_output_tokens=512,
)
generated = await generate_candidates(pool, generation)
candidates = generated.candidates_for_prompt("returns")
```

Feed `candidates` into the existing `AdjudicationSpec` or `TournamentSpec`.
The configured pool name and provider/model identity must match. Distinct
aliases of the same generator identity are rejected; use sample slots instead.
Slot ids bind frozen prompt/instructions, generator identity and sample index,
and remain stable when the declared grid order changes.

`GeneratedCandidate.lineage` records the full generation-definition fingerprint,
frozen prompt/generator, actual response model and accepted-content hash.
Durable exports also include the source run id/output revision. Its `candidate`
property carries this evidence as metadata for downstream capture; judges see
answer text and their rubric, without the lineage metadata.

`prepare_generation` provides the request and acceptance/decoding helpers.
Whitespace-only answers, unknown slots, duplicate accepted slots, foreign
manifests and missing/multiple actual response models fail explicitly.
`GenerationResult` exposes missing slots; `candidates_for_prompt` requires that
prompt's complete grid. The execution helper requires a complete pool response.
`parse_generated_candidate` validates exported slot/prompt/origin identities
and content hash; unknown export fields remain in lineage metadata.
`candidates_from_generation_result` requires the complete durable export before
handing one prompt's candidates to judging.

Sampling uses independent calls, without provider-native n or seed support.
Distinct sample slots do not guarantee different answer text or reproducibility.
See the [durable runs guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-adjudication/docs/runs.md#durable-candidate-generation)
for generation and judging workflows.

## Troubleshooting and next steps

| Symptom | Inspect | Next action |
|---|---|---|
| Judge preparation/eligibility fails | Judge pool alias and exact provider/model identity | Match the configured model and public identity; aliases alone do not establish provenance |
| Missing or recused ballot | Answered/recused counts and origin identities | Keep missing coverage visible; origin recusal is local and is not a loss |
| Inconsistent winner across orders | AB/BA ballots and order-disagreement fields | Preserve both observations instead of treating one order as a stable verdict |

For durable integration only, see [run recovery](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-runs/docs/cli.md#6-troubleshooting-and-recovery).

[Guide index](https://github.com/hosamsh/lmpool/blob/master/README.md) · [Next: lmpool-adjudication[runs]](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-adjudication/docs/runs.md)
