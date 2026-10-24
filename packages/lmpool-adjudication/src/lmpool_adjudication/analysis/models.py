
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from lmpool.errors import ConfigurationError
from lmpool.serialization import json_value
from lmpool.validation import freeze_mapping, require_non_empty_string

from lmpool_adjudication import JudgePanelIdentity, ModelIdentity, PresentationOrder, Verdict


@dataclass(frozen=True, slots=True)
class AnalysisBallot:
    case_id: str
    ballot_id: str
    match_id: str
    candidate_a: str
    candidate_b: str
    judge_id: str
    judge_identity: ModelIdentity
    order: PresentationOrder
    verdict: Verdict | None
    recused: bool = False
    panel: JudgePanelIdentity | None = None
    actual_models: tuple[str, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict)
    recusal_reason: str | None = None

    def __post_init__(self) -> None:
        for name in ("case_id", "ballot_id", "match_id", "candidate_a", "candidate_b", "judge_id"):
            require_non_empty_string(getattr(self, name), name, error_cls=ConfigurationError)
        if self.candidate_a == self.candidate_b:
            raise ConfigurationError("an analysis ballot requires distinct candidates")
        if not isinstance(self.judge_identity, ModelIdentity) or not isinstance(
            self.order, PresentationOrder
        ):
            raise ConfigurationError("analysis ballot requires typed judge identity and order")
        if not isinstance(self.recused, bool) or (self.verdict is None) != self.recused:
            raise ConfigurationError("only recused ballots have no verdict")
        if self.verdict is not None and not isinstance(self.verdict, Verdict):
            raise ConfigurationError("analysis verdict must be typed")
        if self.panel is not None and not isinstance(self.panel, JudgePanelIdentity):
            raise ConfigurationError("analysis panel must be typed")
        if self.recused:
            require_non_empty_string(
                self.recusal_reason, "recusal_reason", error_cls=ConfigurationError
            )
        elif self.recusal_reason is not None:
            raise ConfigurationError("recorded ballot cannot carry a recusal reason")
        if not isinstance(self.actual_models, tuple):
            raise ConfigurationError("actual models must be a tuple")
        for model in self.actual_models:
            require_non_empty_string(model, "actual model", error_cls=ConfigurationError)
        object.__setattr__(self, "actual_models", tuple(self.actual_models))
        object.__setattr__(
            self, "raw", freeze_mapping(self.raw, "raw ballot", error_cls=ConfigurationError)
        )

    @property
    def winner(self) -> str | None:
        if self.verdict not in {Verdict.A, Verdict.B}:
            return None
        first = self.candidate_a if self.order is PresentationOrder.AB else self.candidate_b
        second = self.candidate_b if self.order is PresentationOrder.AB else self.candidate_a
        return first if self.verdict is Verdict.A else second

    @property
    def answered(self) -> bool:
        return not self.recused and self.verdict is not Verdict.ABSTAIN

    @property
    def score_a(self) -> Fraction | None:
        if not self.answered:
            return None
        return (
            Fraction(1, 2)
            if self.verdict is Verdict.TIE
            else Fraction(int(self.winner == self.candidate_a))
        )

    def document(self) -> dict[str, Any]:
        return {
            **dict(self.raw),
            "ballot_id": self.ballot_id,
            "match_id": self.match_id,
            "candidate_a": self.candidate_a,
            "candidate_b": self.candidate_b,
            "judge_id": self.judge_id,
            "judge_identity": {
                "provider": self.judge_identity.provider,
                "model": self.judge_identity.model,
            },
            "presentation_order": self.order.value,
            "status": "recused" if self.recused else "recorded",
            "verdict": None if self.verdict is None else self.verdict.value,
            "winner": self.winner,
            "recusal_reason": self.recusal_reason,
            "actual_response_models": list(self.actual_models),
            **(
                {"panel_identity": None if self.panel is None else self.panel.document()}
                if self.panel is not None or "panel_identity" in self.raw
                else {}
            ),
        }


def ratio(numerator: int, denominator: int) -> Fraction | None:
    return Fraction(numerator, denominator) if denominator else None


@dataclass(frozen=True, slots=True)
class JudgeReport:
    judge_id: str
    identity: ModelIdentity
    actual_models: tuple[str, ...]
    observed_ballots: int
    recused_ballots: int
    abstained_ballots: int
    answered_ballots: int
    decisive_ballots: int
    tied_ballots: int
    first_position_wins: int
    order_groups: int
    partial_order_groups: int
    comparable_order_groups: int
    consistent_order_groups: int
    peer_comparable_matches: int
    peer_agreements: int
    mean_peer_score_deviation: Fraction | None
    peer_deviation_population_std: float | None

    def document(self) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "identity": {"provider": self.identity.provider, "model": self.identity.model},
            "actual_models": list(self.actual_models),
            **{
                name: getattr(self, name)
                for name in (
                    "observed_ballots",
                    "recused_ballots",
                    "abstained_ballots",
                    "answered_ballots",
                    "decisive_ballots",
                    "tied_ballots",
                    "first_position_wins",
                    "order_groups",
                    "partial_order_groups",
                    "comparable_order_groups",
                    "consistent_order_groups",
                    "peer_comparable_matches",
                    "peer_agreements",
                    "peer_deviation_population_std",
                )
            },
            **{
                name: None if value is None else str(value)
                for name, value in (
                    (
                        "first_position_win_rate",
                        ratio(self.first_position_wins, self.decisive_ballots),
                    ),
                    (
                        "order_consistency_rate",
                        ratio(self.consistent_order_groups, self.comparable_order_groups),
                    ),
                    (
                        "peer_agreement_rate",
                        ratio(self.peer_agreements, self.peer_comparable_matches),
                    ),
                    ("mean_peer_score_deviation", self.mean_peer_score_deviation),
                )
            },
        }


@dataclass(frozen=True, slots=True)
class ProtocolReport:
    panel: JudgePanelIdentity | None
    observed_cases: int
    observed_ballots: int
    judges: tuple[JudgeReport, ...]

    def document(self) -> dict[str, Any]:
        return {
            "panel_identity": None if self.panel is None else self.panel.document(),
            "observed_cases": self.observed_cases,
            "observed_ballots": self.observed_ballots,
            "judges": [judge.document() for judge in self.judges],
        }


@dataclass(frozen=True, slots=True)
class AnalysisReport:
    ballots: tuple[AnalysisBallot, ...]
    protocols: tuple[ProtocolReport, ...]

    def document(self) -> dict[str, Any]:
        return {
            "version": 1,
            "scope": "observed ballots only; expected missing/excluded slots are not inferred",
            "interpretation": (
                "descriptive matched evidence; no causal bias or statistical confidence claim"
            ),
            "protocols": [protocol.document() for protocol in self.protocols],
            "ballots": [
                {"case_id": ballot.case_id, "document": json_value(ballot.document())}
                for ballot in self.ballots
            ],
        }
