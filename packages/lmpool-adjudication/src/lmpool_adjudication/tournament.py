
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from lmpool.errors import ConfigurationError
from lmpool.serialization import canonical_hash

from .aggregation import AdjudicationResult, aggregate_adjudication
from .evidence import content_fingerprint
from .models import AdjudicationSpec, BallotTarget, PresentationOrder
from .preparation import PreparedAdjudication, _guidance_receipts, prepare_adjudication


@dataclass(frozen=True, slots=True)
class TournamentSpec:
    adjudication: AdjudicationSpec
    rounds: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.adjudication, AdjudicationSpec):
            raise ConfigurationError("tournament requires an AdjudicationSpec")
        size = len(self.adjudication.candidates)
        if size > 16:
            raise ConfigurationError("exact tournament pairing supports at most 16 candidates")
        rounds = size - 1 if self.rounds is None else self.rounds
        limit = size if size % 2 else size - 1
        if isinstance(rounds, bool) or not isinstance(rounds, int) or not 1 <= rounds <= limit:
            raise ConfigurationError(f"tournament rounds must be between 1 and {limit}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ConfigurationError("tournament seed must be a non-negative integer")
        object.__setattr__(self, "rounds", rounds)

    @property
    def round_count(self) -> int:
        assert self.rounds is not None
        return self.rounds


@dataclass(frozen=True, slots=True)
class TournamentPair:
    candidate_a: str
    candidate_b: str
    rematch: bool = False


@dataclass(frozen=True, slots=True)
class TournamentRound:
    number: int
    pairs: tuple[TournamentPair, ...]
    bye: str | None = None


@dataclass(frozen=True, slots=True)
class TournamentRoundResult:
    round: TournamentRound
    adjudication: AdjudicationResult


@dataclass(frozen=True, slots=True)
class TournamentStanding:
    candidate_id: str
    points: Fraction
    matches: int
    answered_ballots: int
    unresolved_matches: int
    byes: int


@dataclass(frozen=True, slots=True)
class TournamentResult:
    rounds: tuple[TournamentRoundResult, ...]
    standings: tuple[TournamentStanding, ...]
    leaders: tuple[str, ...]
    winner: str | None
    complete: bool


def tournament_slot_id(
    round_number: int, pair_number: int, judge_id: str, order: str, *, prefix: str = ""
) -> str:
    return f"{prefix}r{round_number:03d}-m{pair_number:03d}-{canonical_hash(judge_id)}-{order}"


def prepare_tournament_round(
    spec: TournamentSpec, round: TournamentRound, *, slot_prefix: str = ""
) -> PreparedAdjudication:
    candidates = {candidate.id: candidate for candidate in spec.adjudication.candidates}
    seen: set[str] = set()
    if not 0 <= round.number < spec.round_count:
        raise ConfigurationError("tournament round number is out of range")
    targets: list[BallotTarget] = []
    task_receipt = content_fingerprint(spec.adjudication.task)
    guidance_receipts = _guidance_receipts(spec.adjudication)
    rubric_receipt = (
        None
        if spec.adjudication.panel is None
        else content_fingerprint(spec.adjudication.panel.rubric)
    )
    for index, pair in enumerate(round.pairs):
        if pair.candidate_a == pair.candidate_b:
            raise ConfigurationError("a tournament candidate cannot face itself")
        for candidate_id in (pair.candidate_a, pair.candidate_b):
            if candidate_id not in candidates or candidate_id in seen:
                raise ConfigurationError("tournament round has unknown or repeated candidates")
            seen.add(candidate_id)
        first, second = candidates[pair.candidate_a], candidates[pair.candidate_b]
        match_id = canonical_hash([round.number, first.id, second.id])
        for judge in spec.adjudication.judges:
            reason = "candidate_origin" if judge.identity in {first.origin, second.origin} else None
            for order in PresentationOrder:
                targets.append(
                    BallotTarget(
                        tournament_slot_id(
                            round.number, index, judge.id, order.value, prefix=slot_prefix
                        ),
                        match_id,
                        first,
                        second,
                        judge,
                        order,
                        reason,
                        None
                        if spec.adjudication.panel is None
                        else spec.adjudication.panel.identity,
                        task_receipt=task_receipt,
                        guidance_receipts=guidance_receipts,
                        rubric_receipt=rubric_receipt,
                    )
                )
    if round.bye is not None:
        if round.bye not in candidates or round.bye in seen:
            raise ConfigurationError("tournament bye has an unknown or repeated candidate")
        seen.add(round.bye)
    if seen != set(candidates):
        raise ConfigurationError("a tournament round must include every candidate")
    return prepare_adjudication(spec.adjudication, targets=tuple(targets))


def _standings(
    spec: TournamentSpec,
    history: tuple[TournamentRoundResult, ...],
    *,
    slot_prefix: str = "",
) -> tuple[TournamentStanding, ...]:
    points = {candidate.id: Fraction() for candidate in spec.adjudication.candidates}
    matches = dict.fromkeys(points, 0)
    answers = dict.fromkeys(points, 0)
    unresolved = dict.fromkeys(points, 0)
    byes = dict.fromkeys(points, 0)
    for number, result in enumerate(history):
        if result.round.number != number:
            raise ConfigurationError("tournament history must have consecutive round numbers")
        prepared = prepare_tournament_round(spec, result.round, slot_prefix=slot_prefix)
        summary = aggregate_adjudication(prepared.targets, result.adjudication.ballots)
        if summary != result.adjudication:
            raise ConfigurationError("tournament round summary does not match its ballots")
        if result.round.bye is not None:
            byes[result.round.bye] += 1
            points[result.round.bye] += 1
        for pair in summary.pairs:
            for candidate in (pair.candidate_a, pair.candidate_b):
                matches[candidate] += 1
                answers[candidate] += pair.answered_ballots
                unresolved[candidate] += pair.score_a is None
            if pair.score_a is not None:
                points[pair.candidate_a] += pair.score_a
                points[pair.candidate_b] += 1 - pair.score_a
    return tuple(
        TournamentStanding(
            candidate,
            points[candidate],
            matches[candidate],
            answers[candidate],
            unresolved[candidate],
            byes[candidate],
        )
        for candidate in points
    )


def plan_tournament_round(
    spec: TournamentSpec,
    history: tuple[TournamentRoundResult, ...] = (),
    *,
    slot_prefix: str = "",
) -> TournamentRound:
    if len(history) >= spec.round_count:
        raise ConfigurationError("all tournament rounds are already planned")
    if any(pair.missing_ballot_ids for result in history for pair in result.adjudication.pairs):
        raise ConfigurationError("settle every prior ballot before pairing the next round")
    standings = _standings(spec, history, slot_prefix=slot_prefix)
    prior = {
        frozenset((pair.candidate_a, pair.candidate_b))
        for result in history
        for pair in result.round.pairs
    }
    ranked = sorted(
        standings,
        key=lambda standing: (-standing.points, canonical_hash([spec.seed, standing.candidate_id])),
    )
    ranks = {standing.candidate_id: index for index, standing in enumerate(ranked)}
    scores = {standing.candidate_id: standing.points for standing in standings}
    candidates = tuple(standing.candidate_id for standing in ranked)

    @cache
    def match(remaining: tuple[str, ...]) -> tuple[int, Fraction, int, tuple[tuple[str, str], ...]]:
        if not remaining:
            return 0, Fraction(), 0, ()
        first = remaining[0]
        options = []
        for index, second in enumerate(remaining[1:], start=1):
            rest = match(remaining[1:index] + remaining[index + 1 :])
            options.append(
                (
                    rest[0] + int(frozenset((first, second)) in prior),
                    rest[1] + abs(scores[first] - scores[second]),
                    rest[2] + abs(ranks[first] - ranks[second]),
                    ((first, second), *rest[3]),
                )
            )
        return min(options)

    bye: str | None = None
    if len(candidates) % 2:
        minimum_byes = min(standing.byes for standing in standings)
        choices = [standing.candidate_id for standing in standings if standing.byes == minimum_byes]
        bye = min(
            choices,
            key=lambda candidate: (
                match(tuple(item for item in candidates if item != candidate))[0],
                scores[candidate],
                -ranks[candidate],
            ),
        )
    paired = match(tuple(candidate for candidate in candidates if candidate != bye))[3]
    return TournamentRound(
        len(history),
        tuple(
            TournamentPair(first, second, frozenset((first, second)) in prior)
            for first, second in paired
        ),
        bye,
    )


def aggregate_tournament(
    spec: TournamentSpec,
    history: tuple[TournamentRoundResult, ...],
    *,
    slot_prefix: str = "",
) -> TournamentResult:
    for index, result in enumerate(history):
        if plan_tournament_round(spec, history[:index], slot_prefix=slot_prefix) != result.round:
            raise ConfigurationError("tournament history does not match deterministic pairings")
    standings = tuple(
        sorted(
            _standings(spec, history, slot_prefix=slot_prefix),
            key=lambda standing: (
                -standing.points,
                canonical_hash([spec.seed, standing.candidate_id]),
            ),
        )
    )
    complete = len(history) == spec.round_count and all(
        not pair.missing_ballot_ids for result in history for pair in result.adjudication.pairs
    )
    has_evidence = any(standing.answered_ballots for standing in standings)
    leaders = tuple(
        standing.candidate_id
        for standing in standings
        if has_evidence and standing.points == standings[0].points
    )
    unresolved = any(standing.unresolved_matches for standing in standings)
    winner = leaders[0] if complete and not unresolved and len(leaders) == 1 else None
    return TournamentResult(history, standings, leaders, winner, complete)
