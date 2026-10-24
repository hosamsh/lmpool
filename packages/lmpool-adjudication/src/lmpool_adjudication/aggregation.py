
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from lmpool.errors import ConfigurationError

from .models import BallotTarget, PairwiseBallot, Verdict


@dataclass(frozen=True, slots=True)
class PairwiseResult:
    match_id: str
    candidate_a: str
    candidate_b: str
    expected_ballots: int
    eligible_ballots: int
    answered_ballots: int
    abstained_ballots: int
    recused_ballots: int
    missing_ballot_ids: tuple[str, ...]
    score_a: Fraction | None
    winner: str | None
    order_disagreements: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AdjudicationResult:
    ballots: tuple[PairwiseBallot, ...]
    pairs: tuple[PairwiseResult, ...]


def aggregate_adjudication(
    targets: tuple[BallotTarget, ...], ballots: tuple[PairwiseBallot, ...]
) -> AdjudicationResult:
    expected = {target.id: target for target in targets}
    observed: dict[str, PairwiseBallot] = {}
    for ballot in ballots:
        if ballot.target.id in observed:
            raise ConfigurationError(f"duplicate ballot: {ballot.target.id}")
        if expected.get(ballot.target.id) != ballot.target:
            raise ConfigurationError("ballot does not match the adjudication manifest")
        observed[ballot.target.id] = ballot
    matches: dict[str, list[BallotTarget]] = {}
    for target in targets:
        matches.setdefault(target.match_id, []).append(target)
    pairs: list[PairwiseResult] = []
    for match_id, planned in matches.items():
        first = planned[0]
        present = [observed[target.id] for target in planned if target.id in observed]
        answered = [
            ballot
            for ballot in present
            if not ballot.recused and ballot.verdict is not Verdict.ABSTAIN
        ]
        points = sum(
            (
                Fraction(1, 2)
                if ballot.verdict is Verdict.TIE
                else Fraction(int(ballot.winner == first.candidate_a.id))
                for ballot in answered
            ),
            Fraction(),
        )
        score = points / len(answered) if answered else None
        judge_ballots: dict[str, list[PairwiseBallot]] = {}
        for ballot in present:
            if not ballot.recused:
                judge_ballots.setdefault(ballot.target.judge.id, []).append(ballot)
        disagreement = tuple(
            judge_id
            for judge_id, values in judge_ballots.items()
            if len(values) == 2
            and (values[0].winner, values[0].verdict if values[0].winner is None else None)
            != (values[1].winner, values[1].verdict if values[1].winner is None else None)
        )
        winner = None
        if score is not None and score != Fraction(1, 2):
            winner = first.candidate_a.id if score > Fraction(1, 2) else first.candidate_b.id
        pairs.append(
            PairwiseResult(
                match_id,
                first.candidate_a.id,
                first.candidate_b.id,
                len(planned),
                sum(target.recusal_reason is None for target in planned),
                len(answered),
                sum(ballot.verdict is Verdict.ABSTAIN for ballot in present),
                sum(ballot.recused for ballot in present),
                tuple(target.id for target in planned if target.id not in observed),
                score,
                winner,
                disagreement,
            )
        )
    return AdjudicationResult(
        tuple(observed[target.id] for target in targets if target.id in observed), tuple(pairs)
    )
