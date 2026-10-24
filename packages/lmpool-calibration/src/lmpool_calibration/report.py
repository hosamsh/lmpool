
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from lmpool.serialization import json_value
from lmpool.validation import freeze_mapping
from lmpool_adjudication import ModelIdentity

from .errors import CalibrationError


@dataclass(frozen=True, slots=True)
class MetricValue:
    numerator: int
    denominator: int
    reason: str = ""
    known: bool = True

    def __post_init__(self) -> None:
        if self.numerator < 0 or self.denominator < 0:
            raise CalibrationError("metric counts must be non-negative")
        if self.numerator > self.denominator:
            raise CalibrationError("metric numerator cannot exceed its denominator")

    @property
    def value(self) -> Fraction | None:
        return (
            Fraction(self.numerator, self.denominator) if self.denominator and self.known else None
        )

    def document(self) -> dict[str, Any]:
        value = self.value
        reason = self.reason or ("" if self.denominator else "no eligible observations")
        return {
            "known": self.known,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "value": None if value is None else float(value),
            "ratio": None if value is None else f"{value.numerator}/{value.denominator}",
            "reason": reason,
        }


@dataclass(frozen=True, slots=True)
class OrderMetric:
    order: str
    answered: int
    agreement: MetricValue

    def document(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "answered": self.answered,
            "agreement": self.agreement.document(),
        }


@dataclass(frozen=True, slots=True)
class SliceMetric:
    key: str
    value: str
    agreement: MetricValue

    def document(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "agreement": self.agreement.document(),
        }


@dataclass(frozen=True, slots=True)
class JudgeEvaluation:
    judge_id: str
    identity: ModelIdentity
    actual_models: tuple[str, ...]
    eligible_units: int
    recused_units: int
    incomplete_units: int
    unstable_units: int
    decided_units: int
    duplicate_units: int
    references_available: int
    stable_agreement: MetricValue
    eligible_coverage: MetricValue
    stable_correct_fraction: MetricValue
    per_order: tuple[OrderMetric, ...]
    confusion: Mapping[str, int]
    cohen_kappa: float | None
    kappa_reason: str
    tie_decisions: int
    tie_references: int
    ineligible_units: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "confusion",
            freeze_mapping(self.confusion, "confusion", error_cls=CalibrationError),
        )

    def document(self) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "identity": {"provider": self.identity.provider, "model": self.identity.model},
            "actual_models": list(self.actual_models),
            "coverage": {
                "eligible_units": self.eligible_units,
                "recused_units": self.recused_units,
                "ineligible_units": self.ineligible_units,
                "incomplete_units": self.incomplete_units,
                "unstable_units": self.unstable_units,
                "decided_units": self.decided_units,
                "duplicate_units": self.duplicate_units,
                "references_available": self.references_available,
            },
            "stable_agreement": self.stable_agreement.document(),
            "eligible_coverage": self.eligible_coverage.document(),
            "stable_correct_fraction": self.stable_correct_fraction.document(),
            "per_order": [order.document() for order in self.per_order],
            "confusion": dict(sorted(self.confusion.items())),
            "cohen_kappa": self.cohen_kappa,
            "kappa_reason": self.kappa_reason,
            "tie_decisions": self.tie_decisions,
            "tie_references": self.tie_references,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "stable_agreement": self.stable_agreement.document(),
            "eligible_coverage": self.eligible_coverage.document(),
            "excluded_units": {
                "recused": self.recused_units,
                "ineligible": self.ineligible_units,
                "incomplete": self.incomplete_units,
                "unstable": self.unstable_units,
                "duplicate": self.duplicate_units,
            },
        }


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    benchmark_id: str
    benchmark_fingerprint: str
    split: str | None
    cases_evaluated: int
    matched_evidence: int
    excluded_evidence: Mapping[str, int]
    judges: tuple[JudgeEvaluation, ...]
    slices: tuple[SliceMetric, ...]
    unresolved_cases: tuple[str, ...]
    reason: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def document(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "split": self.split,
            "cases_evaluated": self.cases_evaluated,
            "matched_evidence": self.matched_evidence,
            "excluded_evidence": dict(sorted(self.excluded_evidence.items())),
            "judges": [judge.document() for judge in self.judges],
            "slices": [slice_.document() for slice_ in self.slices],
            "unresolved_cases": list(self.unresolved_cases),
            "reason": self.reason,
            "metadata": json_value(self.metadata),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "split": self.split,
            "cases_evaluated": self.cases_evaluated,
            "matched_evidence": self.matched_evidence,
            "judges": [judge.summary() for judge in self.judges],
            "excluded_evidence": dict(sorted(self.excluded_evidence.items())),
            "unresolved_cases": len(self.unresolved_cases),
            "reason": self.reason,
        }

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "excluded_evidence",
            freeze_mapping(self.excluded_evidence, "exclusions", error_cls=CalibrationError),
        )
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "report.metadata", error_cls=CalibrationError),
        )

    @property
    def usable(self) -> bool:
        return not self.reason


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    benchmark_id: str
    benchmark_fingerprint: str
    policy: str
    matched_cases: tuple[str, ...]
    left: MetricValue
    right: MetricValue
    left_only_cases: tuple[str, ...]
    right_only_cases: tuple[str, ...]
    reason: str = ""

    def document(self) -> dict[str, Any]:
        left = self.left.value
        right = self.right.value
        delta = None if left is None or right is None else float(right - left)
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "policy": self.policy,
            "matched_cases": list(self.matched_cases),
            "left": self.left.document(),
            "right": self.right.document(),
            "delta": delta,
            "left_only_cases": list(self.left_only_cases),
            "right_only_cases": list(self.right_only_cases),
            "reason": self.reason,
        }


__all__ = [
    "ComparisonReport",
    "EvaluationReport",
    "JudgeEvaluation",
    "MetricValue",
    "OrderMetric",
    "SliceMetric",
]
