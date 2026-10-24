
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction

from lmpool.errors import ConfigurationError

from lmpool_adjudication import JudgePanelIdentity, ModelIdentity, PresentationOrder, Verdict

from .models import AnalysisBallot, AnalysisReport, JudgeReport, ProtocolReport


def analyze_ballots(ballots: Sequence[AnalysisBallot]) -> AnalysisReport:
    if not isinstance(ballots, Sequence) or any(
        not isinstance(ballot, AnalysisBallot) for ballot in ballots
    ):
        raise ConfigurationError("analysis requires typed AnalysisBallot values")
    ordered = tuple(
        sorted(
            ballots,
            key=lambda row: (
                row.case_id,
                row.match_id,
                row.judge_id,
                row.order.value,
                row.ballot_id,
            ),
        )
    )
    observed_ids: set[tuple[str, str]] = set()
    grouped: dict[JudgePanelIdentity | None, list[AnalysisBallot]] = defaultdict(list)
    panels: dict[str, JudgePanelIdentity] = {}
    for ballot in ordered:
        key = (ballot.case_id, ballot.ballot_id)
        if key in observed_ids:
            raise ConfigurationError("duplicate analysis ballot id within a case")
        observed_ids.add(key)
        if ballot.panel is not None:
            known = panels.setdefault(ballot.panel.fingerprint, ballot.panel)
            if known != ballot.panel:
                raise ConfigurationError("panel fingerprint has conflicting identity labels")
        grouped[ballot.panel].append(ballot)
    protocols = tuple(
        _protocol(panel, rows)
        for panel, rows in sorted(
            grouped.items(), key=lambda item: "" if item[0] is None else item[0].fingerprint
        )
    )
    return AnalysisReport(ordered, protocols)


def _protocol(panel: JudgePanelIdentity | None, rows: list[AnalysisBallot]) -> ProtocolReport:
    identities: dict[str, ModelIdentity] = {}
    pairs: dict[tuple[str, str], tuple[str, str]] = {}
    groups: dict[tuple[str, str, str], dict[PresentationOrder, AnalysisBallot]] = defaultdict(dict)
    by_judge: dict[str, list[AnalysisBallot]] = defaultdict(list)
    for row in rows:
        identity = identities.setdefault(row.judge_id, row.judge_identity)
        if identity != row.judge_identity:
            raise ConfigurationError("judge id changes configured identity within one protocol")
        match = (row.case_id, row.match_id)
        pair = pairs.setdefault(match, (row.candidate_a, row.candidate_b))
        if pair != (row.candidate_a, row.candidate_b):
            raise ConfigurationError("match id changes original candidate ordering")
        orders = groups[(row.case_id, row.match_id, row.judge_id)]
        if row.order in orders:
            raise ConfigurationError("duplicate judge presentation order within a match")
        orders[row.order] = row
        by_judge[row.judge_id].append(row)
    scores: dict[tuple[str, str], dict[str, Fraction]] = defaultdict(dict)
    consistent: dict[str, int] = defaultdict(int)
    comparable: dict[str, int] = defaultdict(int)
    partial: dict[str, int] = defaultdict(int)
    counts: dict[str, int] = defaultdict(int)
    for (case_id, match_id, judge), orders in groups.items():
        counts[judge] += 1
        if len(orders) != 2:
            partial[judge] += 1
            continue
        ab, ba = orders[PresentationOrder.AB], orders[PresentationOrder.BA]
        first, second = ab.score_a, ba.score_a
        if first is None or second is None:
            continue
        comparable[judge] += 1
        consistent[judge] += int(ab.winner == ba.winner)
        scores[(case_id, match_id)][judge] = (first + second) / 2
    deviations: dict[str, list[Fraction]] = defaultdict(list)
    agreements: dict[str, int] = defaultdict(int)
    for judges in scores.values():
        if len(judges) < 2:
            continue
        for judge, score in judges.items():
            peer = sum((value for key, value in judges.items() if key != judge), Fraction()) / (
                len(judges) - 1
            )
            deviations[judge].append(score - peer)
            agreements[judge] += int(
                (score > Fraction(1, 2), score < Fraction(1, 2))
                == (peer > Fraction(1, 2), peer < Fraction(1, 2))
            )
    reports = []
    for judge, observed in sorted(by_judge.items()):
        deltas = deviations[judge]
        mean = sum(deltas, Fraction()) / len(deltas) if deltas else None
        spread = (
            None
            if mean is None
            else math.sqrt(
                float(sum(((value - mean) ** 2 for value in deltas), Fraction()) / len(deltas))
            )
        )
        reports.append(
            JudgeReport(
                judge,
                identities[judge],
                tuple(sorted({model for row in observed for model in row.actual_models})),
                len(observed),
                sum(row.recused for row in observed),
                sum(row.verdict is Verdict.ABSTAIN for row in observed),
                sum(row.answered for row in observed),
                sum(row.verdict in {Verdict.A, Verdict.B} for row in observed),
                sum(row.verdict is Verdict.TIE for row in observed),
                sum(row.verdict is Verdict.A for row in observed),
                counts[judge],
                partial[judge],
                comparable[judge],
                consistent[judge],
                len(deltas),
                agreements[judge],
                mean,
                spread,
            )
        )
    return ProtocolReport(panel, len({row.case_id for row in rows}), len(rows), tuple(reports))
