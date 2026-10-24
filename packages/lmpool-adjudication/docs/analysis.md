# lmpool-adjudication

[Guide index](https://github.com/hosamsh/lmpool/blob/master/README.md) · [Setup](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md) · [Glossary](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md#terms)

Optional descriptive analysis of preserved adjudication ballots. Install with
`uv add lmpool-adjudication`. It imports only public core/helper values;
it has no runs, batch engine, persistence or provider lifecycle dependency.

## First report without providers

Use [shared setup](https://github.com/hosamsh/lmpool/blob/master/.process/SETUP.md). Save `analyze.py` in your application
directory and run `uv run python analyze.py`. This complete offline fixture
creates both raw ballots; no saved run or external file is needed.

<!-- doc-test: script=analyze.py -->
```python
import json
import sys
from lmpool_adjudication.analysis import analyze_ballots, parse_ballot

raw_ballots = [
    {"ballot_id": f"reviewer:{order}", "match_id": "capital",
     "candidate_a": "paris", "candidate_b": "london", "judge_id": "reviewer",
     "judge_identity": {"provider": "fixture", "model": "judge-v1"},
     "presentation_order": order, "verdict": verdict, "winner": "paris",
     "status": "recorded", "recusal_reason": None,
     "actual_response_models": ["judge-v1"]}
    for order, verdict in (("ab", "a"), ("ba", "b"))
]
ballots = [parse_ballot(document, case_id="policy-case-1") for document in raw_ballots]
report = analyze_ballots(ballots).document()
if __name__ == "__main__":
    sys.stdout.write(json.dumps(report["protocols"][0]["judges"][0]) + "\n")
```

Selected deterministic output fields: `{"answered_ballots": 2,
"order_consistency_rate": "1", "peer_agreement_rate": null}`. Both orders chose
Paris, so consistency is 1. There is no other judge for a peer denominator;
null remains visible. Replace `raw_ballots` with a JSON list loaded using
`json.loads(Path("ballots.json").read_text())` (import `Path` from `pathlib`).

## Interpret and customize

Use raw ballot payloads from judging result projections or `BallotView.payload`.
Pass explicit case ids to separate repeated evaluations; the library cannot
infer independent research samples from run ids. Candidate A/B are the original
stable pair, while `presentation_order` controls which was shown first. Parsing
validates verdict/winner/order consistency and retains all unknown raw fields
immutably. Duplicated ballots/orders, changed judge identities, conflicting
panel labels and changed original pairs fail explicitly. Panels form separate
reports. A null panel records an unversioned protocol; identical prompts cannot
be verified from these ballots.

Each judge report includes:

- Observed, recused, abstained, answered, decisive and tied ballot counts.
- First-position win rate: verdict `a` wins divided by decisive `a`/`b` ballots.
- Order consistency: equal stable winner/tie outcomes across complete answered
  AB/BA pairs, divided by comparable pairs. Partial pairs are counted separately;
  pairs with a recusal or abstention stay outside that denominator.
- Matched peer agreement and mean candidate-A score deviation: each judge's
  complete AB/BA score (tie = 1/2) compared with the equal-weight mean of the
  other complete judges on the same case/match. No peer evidence gives null.
- Population standard deviation of those matched deviations, with the number
  of comparable matches. One observation has descriptive dispersion zero.

Rates and deviations serialize as exact fraction strings. Recusals and
abstentions never become losses. Missing/excluded planned slots cannot be
reconstructed from observed rows; use the run's coverage/exclusion projections
alongside this report. Peer deviations depend on original candidate ordering
and peer composition. These summaries support inspection, without causal bias,
confidence, significance, calibration or model-quality ranking claims.

The analysis makes no model calls and describes those saved judgments; it does not
estimate causal bias, confidence or model quality. For measured human agreement,
continue with the [calibration guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/README.md).

## Troubleshooting and next steps

| Symptom | Inspect | Next action |
|---|---|---|
| Conflicting/duplicate ballots | Parser exception and the offending ballot/case IDs | Preserve separate source execution/case identities; resolve conflicting exports before parsing |
| Null rate | That rate's explicit denominator | Report unavailable evidence; do not substitute zero or infer unobserved slots |
| Unexpected order/peer coverage | Protocol, judge identities and AB/BA observations | Compare compatible observations; keep missing partners visible |

This library parses saved evidence without a worker or run database. For human
references and expected coverage, use the calibration guide below.

[Guide index](https://github.com/hosamsh/lmpool/blob/master/README.md) · [Next: lmpool-calibration](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-calibration/README.md)
