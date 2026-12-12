from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

from lmpool.serialization import json_value
from lmpool.validation import (
    expect_mapping,
    freeze_mapping,
    require_positive_int,
    required_string,
)

from ._configuration import _owned, configuration_schema
from .errors import CalibrationError
from .regression import RegressionOutcome
from .report import EvaluationReport


@dataclass(frozen=True, slots=True)
class EvaluationGatePolicy:
    min_agreement: float = 0.75
    min_coverage: float = 0.90
    min_cases: int = 1
    min_cases_per_judge: int = 1
    min_groups: int = 1
    require_known_coverage: bool = True
    allow_unresolved_cases: bool = False
    judge_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        return cls(**_owned(value, cls))

    @classmethod
    def schema(cls) -> dict[str, Any]:
        return configuration_schema(
            cls,
            {
                "min_agreement": {"type": "number", "minimum": 0, "maximum": 1},
                "min_coverage": {"type": "number", "minimum": 0, "maximum": 1},
                "min_cases": {"type": "integer", "minimum": 1},
                "min_cases_per_judge": {"type": "integer", "minimum": 1},
                "min_groups": {"type": "integer", "minimum": 1},
                "require_known_coverage": {"type": "boolean"},
                "allow_unresolved_cases": {"type": "boolean"},
                "judge_id": {"type": ["string", "null"], "minLength": 1},
                "metadata": {"type": "object"},
            },
        )

    def __post_init__(self) -> None:
        for name in ("min_agreement", "min_coverage"):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not 0.0 <= float(val) <= 1.0
            ):
                raise CalibrationError(f"policy.{name} must lie within [0, 1]")
            object.__setattr__(self, name, float(val))
        require_positive_int(self.min_cases, "policy.min_cases", error_cls=CalibrationError)
        require_positive_int(
            self.min_cases_per_judge, "policy.min_cases_per_judge", error_cls=CalibrationError
        )
        require_positive_int(self.min_groups, "policy.min_groups", error_cls=CalibrationError)
        for flag in ("require_known_coverage", "allow_unresolved_cases"):
            if not isinstance(getattr(self, flag), bool):
                raise CalibrationError(f"policy.{flag} must be a boolean")
        if self.judge_id is not None:
            required_string(self.judge_id, "policy.judge_id", error_cls=CalibrationError)
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "policy.metadata", error_cls=CalibrationError),
        )

    def document(self) -> dict[str, Any]:
        return {
            "min_agreement": self.min_agreement,
            "min_coverage": self.min_coverage,
            "min_cases": self.min_cases,
            "min_cases_per_judge": self.min_cases_per_judge,
            "min_groups": self.min_groups,
            "require_known_coverage": self.require_known_coverage,
            "allow_unresolved_cases": self.allow_unresolved_cases,
            "judge_id": self.judge_id,
            "metadata": json_value(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class JudgeGateDecision:
    judge_id: str
    outcome: RegressionOutcome
    reasons: tuple[str, ...]
    observed_agreement: float | None
    observed_coverage: float | None
    coverage_known: bool
    decided_cases: int
    eligible_cases: int
    matched_groups: int

    def document(self) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "outcome": self.outcome.value,
            "reasons": list(self.reasons),
            "observed_agreement": self.observed_agreement,
            "observed_coverage": self.observed_coverage,
            "coverage_known": self.coverage_known,
            "decided_cases": self.decided_cases,
            "eligible_cases": self.eligible_cases,
            "matched_groups": self.matched_groups,
        }


@dataclass(frozen=True, slots=True)
class EvaluationGateDecision:
    outcome: RegressionOutcome
    reasons: tuple[str, ...]
    benchmark_id: str
    benchmark_fingerprint: str
    observed_agreement: float | None
    observed_coverage: float | None
    cases_evaluated: int
    matched_groups: int
    unresolved_cases: int
    judges: tuple[JudgeGateDecision, ...]
    policy: EvaluationGatePolicy

    @property
    def passed(self) -> bool:
        return self.outcome is RegressionOutcome.PASS

    def document(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "benchmark_id": self.benchmark_id,
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "observed_agreement": self.observed_agreement,
            "observed_coverage": self.observed_coverage,
            "cases_evaluated": self.cases_evaluated,
            "matched_groups": self.matched_groups,
            "unresolved_cases": self.unresolved_cases,
            "judges": [judge.document() for judge in self.judges],
            "policy": self.policy.document(),
        }


def _metric_float(metric: Mapping[str, Any]) -> float | None:
    value = metric.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _metric_int(metric: Mapping[str, Any], key: str) -> int:
    value = metric.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def evaluate_gate(
    report: EvaluationReport | Mapping[str, Any],
    policy: EvaluationGatePolicy | None = None,
) -> EvaluationGateDecision:
    """Evaluate a calibration EvaluationReport against a strict gate policy.

    Returns RegressionOutcome.PASS, FAIL, or INSUFFICIENT. Missing or unknown
    coverage, unresolved benchmark references, or insufficient group/case
    support always yield INSUFFICIENT (never PASS).
    """
    active_policy = policy or EvaluationGatePolicy()
    doc = (
        report.document()
        if isinstance(report, EvaluationReport)
        else expect_mapping(report, "report", error_cls=CalibrationError)
    )
    benchmark_id = str(doc.get("benchmark_id") or "")
    benchmark_fingerprint = str(doc.get("benchmark_fingerprint") or "")
    reason = str(doc.get("reason") or "")
    cases_evaluated = int(doc.get("cases_evaluated") or 0)
    raw_unresolved = doc.get("unresolved_cases")
    unresolved_count = (
        len(raw_unresolved)
        if isinstance(raw_unresolved, Sequence) and not isinstance(raw_unresolved, (str, bytes))
        else (raw_unresolved if isinstance(raw_unresolved, int) else 0)
    )
    raw_meta = doc.get("metadata")
    metadata: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
    raw_case_results = metadata.get("case_results")
    case_results: Sequence[Any] = (
        raw_case_results
        if isinstance(raw_case_results, Sequence) and not isinstance(raw_case_results, (str, bytes))
        else ()
    )

    reasons: list[str] = []
    insufficient = False
    failed = False

    if reason:
        insufficient = True
        reasons.append(f"report_unusable:{reason}")
    if unresolved_count > 0 and not active_policy.allow_unresolved_cases:
        insufficient = True
        reasons.append("unresolved_references")
    if cases_evaluated < active_policy.min_cases:
        insufficient = True
        reasons.append("insufficient_cases")

    raw_judges = doc.get("judges")
    judges_seq: Sequence[Mapping[str, Any]] = (
        [item for item in raw_judges if isinstance(item, Mapping)]
        if isinstance(raw_judges, Sequence) and not isinstance(raw_judges, (str, bytes))
        else ()
    )
    selected_judges = (
        [j for j in judges_seq if str(j.get("judge_id") or "") == active_policy.judge_id]
        if active_policy.judge_id is not None
        else list(judges_seq)
    )

    if not selected_judges:
        insufficient = True
        reasons.append("no_matching_judge")

    judge_decisions: list[JudgeGateDecision] = []
    all_groups: set[str] = set()
    all_decided_cases: set[str] = set()
    for judge_doc in selected_judges:
        jid = str(judge_doc.get("judge_id") or "")
        agreement_metric = (
            judge_doc.get("stable_agreement")
            if isinstance(judge_doc.get("stable_agreement"), Mapping)
            else {}
        )
        coverage_metric = (
            judge_doc.get("eligible_coverage")
            if isinstance(judge_doc.get("eligible_coverage"), Mapping)
            else {}
        )
        obs_agreement = _metric_float(agreement_metric)
        obs_coverage = _metric_float(coverage_metric)
        coverage_known = bool(coverage_metric.get("known", False))
        decided_cases = _metric_int(agreement_metric, "denominator")
        eligible_cases = _metric_int(coverage_metric, "denominator")

        judge_groups: set[str] = set()
        judge_case_ids: set[str] = set()
        for row in case_results:
            if not isinstance(row, Mapping):
                continue
            if str(row.get("judge_id") or "") != jid:
                continue
            if row.get("status") != "eligible":
                continue
            if row.get("decision") is None or row.get("correct") is None:
                continue
            cid = row.get("case_id")
            if isinstance(cid, str) and cid:
                judge_case_ids.add(cid)
            gid = row.get("group_id")
            if isinstance(gid, str) and gid:
                judge_groups.add(gid)
        matched_groups = len(judge_groups) if case_results else decided_cases
        all_groups.update(judge_groups)
        all_decided_cases.update(judge_case_ids)

        j_reasons: list[str] = []
        j_insufficient = False
        j_failed = False

        if active_policy.require_known_coverage and not coverage_known:
            j_insufficient = True
            j_reasons.append("unknown_expected_coverage")
        if obs_coverage is None or obs_coverage < active_policy.min_coverage:
            j_insufficient = True
            j_reasons.append("insufficient_coverage")
        if decided_cases < active_policy.min_cases_per_judge or obs_agreement is None:
            j_insufficient = True
            j_reasons.append("insufficient_decided_cases")
        if matched_groups < active_policy.min_groups:
            j_insufficient = True
            j_reasons.append("insufficient_groups")
        if obs_agreement is not None and obs_agreement < active_policy.min_agreement:
            j_failed = True
            j_reasons.append("agreement_below_threshold")

        if j_failed:
            j_outcome = RegressionOutcome.FAIL
            failed = True
        elif j_insufficient:
            j_outcome = RegressionOutcome.INSUFFICIENT
            insufficient = True
        else:
            j_outcome = RegressionOutcome.PASS

        for item in j_reasons:
            if item not in reasons:
                reasons.append(item)

        judge_decisions.append(
            JudgeGateDecision(
                judge_id=jid,
                outcome=j_outcome,
                reasons=tuple(j_reasons),
                observed_agreement=obs_agreement,
                observed_coverage=obs_coverage,
                coverage_known=coverage_known,
                decided_cases=decided_cases,
                eligible_cases=eligible_cases,
                matched_groups=matched_groups,
            )
        )

    distinct_decided_cases = (
        len(all_decided_cases)
        if case_results
        else max((j.decided_cases for j in judge_decisions), default=0)
    )
    if distinct_decided_cases < active_policy.min_cases:
        insufficient = True
        if "insufficient_decided_cases" not in reasons:
            reasons.append("insufficient_decided_cases")

    observed_agreements = [
        j.observed_agreement for j in judge_decisions if j.observed_agreement is not None
    ]
    observed_coverages = [
        j.observed_coverage for j in judge_decisions if j.observed_coverage is not None
    ]
    overall_agreement = (
        round(min(observed_agreements), 6) if observed_agreements else None
    )
    overall_coverage = (
        round(min(observed_coverages), 6) if observed_coverages else None
    )
    overall_groups = (
        len(all_groups)
        if all_groups
        else (min((j.matched_groups for j in judge_decisions), default=0))
    )

    if failed:
        outcome = RegressionOutcome.FAIL
    elif insufficient:
        outcome = RegressionOutcome.INSUFFICIENT
    else:
        outcome = RegressionOutcome.PASS

    return EvaluationGateDecision(
        outcome=outcome,
        reasons=tuple(reasons),
        benchmark_id=benchmark_id,
        benchmark_fingerprint=benchmark_fingerprint,
        observed_agreement=overall_agreement,
        observed_coverage=overall_coverage,
        cases_evaluated=cases_evaluated,
        matched_groups=overall_groups,
        unresolved_cases=unresolved_count,
        judges=tuple(judge_decisions),
        policy=active_policy,
    )


GATE_EXIT_CODES: Mapping[RegressionOutcome, int] = {
    RegressionOutcome.PASS: 0,
    RegressionOutcome.FAIL: 1,
    RegressionOutcome.INSUFFICIENT: 2,
}


def gate_exit_code(outcome: RegressionOutcome) -> int:
    """Return the canonical CI exit code for a gate outcome (0=PASS, 1=FAIL, 2=INSUFFICIENT)."""
    return GATE_EXIT_CODES[outcome]


__all__ = [
    "GATE_EXIT_CODES",
    "EvaluationGateDecision",
    "EvaluationGatePolicy",
    "JudgeGateDecision",
    "evaluate_gate",
    "gate_exit_code",
]
