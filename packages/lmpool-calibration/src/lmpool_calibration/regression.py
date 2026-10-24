
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Self

from lmpool.serialization import json_value
from lmpool.validation import expect_sequence, freeze_mapping, require_positive_int, required_string
from lmpool_adjudication import BallotEvidence

from ._configuration import _owned, configuration_schema
from ._evidence import match_protocols
from .benchmark import Benchmark
from .errors import CalibrationError
from .evaluation_spec import EvaluationSpec
from .manifest import EvidenceManifest
from .report import MetricValue
from .uncertainty import ResamplingSpec, grouped_interval


@dataclass(frozen=True, slots=True)
class TestAccessManifest:
    benchmark_fingerprint: str
    access_count: int
    purpose: str = "frozen_regression"

    def __post_init__(self) -> None:
        required_string(self.benchmark_fingerprint, "test benchmark", error_cls=CalibrationError)
        required_string(self.purpose, "test access purpose", error_cls=CalibrationError)
        require_positive_int(self.access_count, "test access count", error_cls=CalibrationError)

    def document(self) -> dict[str, Any]:
        return {
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "access_count": self.access_count,
            "purpose": self.purpose,
        }


class RegressionOutcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    INSUFFICIENT = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class SliceComparison:
    key: str
    value: str
    baseline: MetricValue
    candidate: MetricValue
    matched: int
    expected: int = 0

    def document(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "baseline": self.baseline.document(),
            "candidate": self.candidate.document(),
            "matched": self.matched,
            "expected": self.expected,
        }


@dataclass(frozen=True, slots=True)
class RegressionComparison:
    benchmark_id: str
    benchmark_fingerprint: str
    overall_baseline: MetricValue
    overall_candidate: MetricValue
    matched_cases: tuple[str, ...]
    slices: tuple[SliceComparison, ...]
    expected_cases: int = 0
    coverage_known: bool = False
    matched_groups: int = 0
    class_support: Mapping[str, int] = field(default_factory=dict)
    interval: Mapping[str, Any] = field(default_factory=dict)
    identities: Mapping[str, Any] = field(default_factory=dict)
    test_access: TestAccessManifest | None = None

    def __post_init__(self) -> None:
        for name in ("class_support", "interval", "identities"):
            object.__setattr__(
                self, name, freeze_mapping(getattr(self, name), name, error_cls=CalibrationError)
            )

    def document(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "overall_baseline": self.overall_baseline.document(),
            "overall_candidate": self.overall_candidate.document(),
            "matched_cases": list(self.matched_cases),
            "slices": [slice_.document() for slice_ in self.slices],
            "expected_cases": self.expected_cases,
            "coverage_known": self.coverage_known,
            "matched_groups": self.matched_groups,
            "class_support": dict(self.class_support),
            "interval": dict(self.interval),
            "identities": json_value(self.identities),
            "test_access": None if self.test_access is None else self.test_access.document(),
        }


def regression_comparison(
    benchmark: Benchmark,
    baseline: Sequence[BallotEvidence],
    candidate: Sequence[BallotEvidence],
    *,
    slices: Sequence[str] = (),
    spec: EvaluationSpec | None = None,
    baseline_manifest: EvidenceManifest | None = None,
    candidate_manifest: EvidenceManifest | None = None,
    resampling: ResamplingSpec | None = None,
    test_access: TestAccessManifest | None = None,
) -> RegressionComparison:
    spec = spec or EvaluationSpec()
    if test_access is not None and test_access.benchmark_fingerprint != benchmark.fingerprint:
        raise CalibrationError("test access manifest belongs to a different benchmark")
    prepared = match_protocols(
        benchmark,
        baseline,
        candidate,
        replace(spec, manifest=baseline_manifest or spec.manifest),
        replace(spec, manifest=candidate_manifest or spec.manifest),
    )
    baseline_decisions, candidate_decisions = prepared.left, prepared.right
    references, case_by_id, matched = prepared.references, prepared.cases, prepared.matched

    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for case_id in references:
        case = case_by_id[case_id]
        for key in slices:
            grouped[(key, case.slices.get(key, "<missing>"))].append(case_id)
    matched_set = set(matched)
    slice_comparisons = []
    for (key, value), ids in sorted(grouped.items()):
        selected = tuple(cid for cid in ids if cid in matched_set)
        slice_comparisons.append(
            SliceComparison(
                key=key,
                value=value,
                baseline=MetricValue(
                    prepared.correct(baseline_decisions, selected),
                    len(selected),
                ),
                candidate=MetricValue(
                    prepared.correct(candidate_decisions, selected),
                    len(selected),
                ),
                matched=len(selected),
                expected=len(ids),
            )
        )
    return RegressionComparison(
        benchmark_id=benchmark.id,
        benchmark_fingerprint=benchmark.fingerprint,
        overall_baseline=MetricValue(prepared.correct(baseline_decisions, matched), len(matched)),
        overall_candidate=MetricValue(prepared.correct(candidate_decisions, matched), len(matched)),
        matched_cases=matched,
        slices=tuple(slice_comparisons),
        expected_cases=len(references),
        test_access=test_access,
        matched_groups=len({case_by_id[cid].group_id for cid in matched}),
        class_support={
            label: sum(references[cid].label == label for cid in matched)
            for label in {ref.label for ref in references.values()}
            if label is not None
        },
        interval={}
        if resampling is None
        else grouped_interval(
            [
                (
                    case_by_id[cid].group_id,
                    float(candidate_decisions[cid].value == references[cid].label)
                    - float(baseline_decisions[cid].value == references[cid].label),
                )
                for cid in matched
            ],
            resampling,
        ),
        identities={
            "baseline": sorted(
                {
                    str(
                        (
                            ballot.judge_identity,
                            ballot.panel,
                            ballot.actual_models,
                            ballot.probability_contract,
                        )
                    )
                    for ballot in baseline
                }
            ),
            "candidate": sorted(
                {
                    str(
                        (
                            ballot.judge_identity,
                            ballot.panel,
                            ballot.actual_models,
                            ballot.probability_contract,
                        )
                    )
                    for ballot in candidate
                }
            ),
        },
        coverage_known=(baseline_manifest or spec.manifest) is not None
        and (candidate_manifest or spec.manifest) is not None,
    )


@dataclass(frozen=True, slots=True)
class RegressionPolicy:
    direction: str = "higher_is_better"
    tolerance: float = 0.0
    min_coverage: float = 1.0
    min_groups: int = 1
    min_class_support: int = 1
    require_interval: bool = False
    min_matched_cases: int = 1
    min_slice_support: int = 1
    require_slices: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        return cls(**_owned(value, cls))

    @classmethod
    def schema(cls) -> dict[str, Any]:
        slices = {"type": "array", "items": {"type": "string", "minLength": 1}, "uniqueItems": True}
        return configuration_schema(
            cls,
            {
                "direction": {"type": "string", "enum": ["higher_is_better", "lower_is_better"]},
                "tolerance": {"type": "number", "minimum": 0},
                "min_coverage": {"type": "number", "minimum": 0, "maximum": 1},
                **{
                    name: {"type": "integer", "minimum": 1}
                    for name in (
                        "min_groups",
                        "min_class_support",
                        "min_matched_cases",
                        "min_slice_support",
                    )
                },
                "require_interval": {"type": "boolean"},
                "require_slices": slices,
                "metadata": {"type": "object"},
            },
        )

    def __post_init__(self) -> None:
        if self.direction not in {"higher_is_better", "lower_is_better"}:
            raise CalibrationError("direction must be higher_is_better or lower_is_better")
        if (
            isinstance(self.tolerance, bool)
            or not isinstance(self.tolerance, (int, float))
            or not math.isfinite(self.tolerance)
            or self.tolerance < 0
        ):
            raise CalibrationError("tolerance must be a non-negative number")
        if (
            isinstance(self.min_coverage, bool)
            or not isinstance(self.min_coverage, (float, int))
            or not 0 <= self.min_coverage <= 1
        ):
            raise CalibrationError("min_coverage must lie within [0, 1]")
        require_positive_int(self.min_groups, "policy.min_groups", error_cls=CalibrationError)
        require_positive_int(
            self.min_class_support, "policy.min_class_support", error_cls=CalibrationError
        )
        if not isinstance(self.require_interval, bool):
            raise CalibrationError("require_interval must be a boolean")
        require_positive_int(
            self.min_matched_cases, "policy.min_matched_cases", error_cls=CalibrationError
        )
        require_positive_int(
            self.min_slice_support, "policy.min_slice_support", error_cls=CalibrationError
        )
        expect_sequence(self.require_slices, "policy.require_slices", error_cls=CalibrationError)
        slices = tuple(
            required_string(key, "policy slice key", error_cls=CalibrationError)
            for key in self.require_slices
        )
        if len(set(slices)) != len(slices):
            raise CalibrationError("policy slice keys must be unique")
        object.__setattr__(self, "tolerance", float(self.tolerance))
        object.__setattr__(self, "require_slices", slices)
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "policy.metadata", error_cls=CalibrationError),
        )

    def document(self) -> dict[str, Any]:
        return {
            "min_coverage": self.min_coverage,
            "min_groups": self.min_groups,
            "min_class_support": self.min_class_support,
            "require_interval": self.require_interval,
            "direction": self.direction,
            "tolerance": self.tolerance,
            "min_matched_cases": self.min_matched_cases,
            "min_slice_support": self.min_slice_support,
            "require_slices": list(self.require_slices),
            "metadata": json_value(self.metadata),
        }

    def signed_delta(self, baseline: float, candidate: float) -> float:
        delta = candidate - baseline
        return delta if self.direction == "higher_is_better" else -delta


@dataclass(frozen=True, slots=True)
class SliceDecision:
    key: str
    value: str
    status: RegressionOutcome
    delta: float | None
    support: int

    def document(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "status": self.status.value,
            "delta": self.delta,
            "support": self.support,
        }


@dataclass(frozen=True, slots=True)
class RegressionDecision:
    outcome: RegressionOutcome
    reasons: tuple[str, ...]
    overall_delta: float | None
    baseline: MetricValue
    candidate: MetricValue
    matched_cases: int
    slices: tuple[SliceDecision, ...]
    exploratory: bool

    def document(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "reasons": list(self.reasons),
            "overall_delta": self.overall_delta,
            "baseline": self.baseline.document(),
            "candidate": self.candidate.document(),
            "matched_cases": self.matched_cases,
            "slices": [slice_.document() for slice_ in self.slices],
            "exploratory": self.exploratory,
        }


def evaluate_regression(
    policy: RegressionPolicy,
    comparison: RegressionComparison,
    *,
    test_access_count: int = 1,
) -> RegressionDecision:
    if comparison.test_access is not None:
        if test_access_count != 1 and test_access_count != comparison.test_access.access_count:
            raise CalibrationError("test access count contradicts the captured manifest")
        test_access_count = comparison.test_access.access_count

    if (
        not isinstance(test_access_count, int)
        or isinstance(test_access_count, bool)
        or test_access_count < 1
    ):
        raise CalibrationError("test_access_count must be a positive integer")
    reasons: list[str] = []
    failed = False
    insufficient = False

    baseline_value = comparison.overall_baseline.value
    candidate_value = comparison.overall_candidate.value
    matched = len(comparison.matched_cases)
    overall_delta: float | None = None
    if comparison.matched_groups < policy.min_groups:
        insufficient = True
        reasons.append("insufficient_groups")
    if not comparison.class_support or any(
        count < policy.min_class_support for count in comparison.class_support.values()
    ):
        insufficient = True
        reasons.append("insufficient_class_support")
    if policy.require_interval:
        bound = comparison.interval.get(
            "lower" if policy.direction == "higher_is_better" else "upper"
        )
        if bound is None:
            insufficient = True
            reasons.append("uncertainty_unavailable")
        elif (bound if policy.direction == "higher_is_better" else -bound) < -policy.tolerance:
            insufficient = True
            reasons.append("uncertainty_does_not_establish_tolerance")
    if not comparison.coverage_known:
        insufficient = True
        reasons.append("unknown_expected_coverage")
    if not comparison.expected_cases or matched / comparison.expected_cases < policy.min_coverage:
        insufficient = True
        reasons.append("insufficient_coverage")
    if matched < policy.min_matched_cases or baseline_value is None or candidate_value is None:
        insufficient = True
        reasons.append("insufficient_matched_cases")
    else:
        overall_delta = float(candidate_value) - float(baseline_value)
        if policy.signed_delta(float(baseline_value), float(candidate_value)) < -policy.tolerance:
            failed = True
            reasons.append("overall_regression")

    slice_decisions: list[SliceDecision] = []
    for key in policy.require_slices:
        matching = [slice_ for slice_ in comparison.slices if slice_.key == key]
        if not matching:
            insufficient = True
            reasons.append(f"slice_missing:{key}")
            continue
        for slice_ in matching:
            decision = _gate_slice(policy, slice_)
            slice_decisions.append(decision)
            if decision.status is RegressionOutcome.FAIL:
                failed = True
                reasons.append(f"slice_regression:{slice_.key}={slice_.value}")
            elif decision.status is RegressionOutcome.INSUFFICIENT:
                insufficient = True
                reasons.append(f"slice_insufficient:{slice_.key}={slice_.value}")
    for slice_ in comparison.slices:
        if slice_.key not in set(policy.require_slices):
            slice_decisions.append(_gate_slice(policy, slice_))

    exploratory = test_access_count > 1
    if exploratory:
        reasons.append("exploratory_repeated_test_access")

    if failed:
        outcome = RegressionOutcome.FAIL
    elif insufficient:
        outcome = RegressionOutcome.INSUFFICIENT
    else:
        outcome = RegressionOutcome.PASS
    return RegressionDecision(
        outcome=outcome,
        reasons=tuple(reasons),
        overall_delta=overall_delta,
        baseline=comparison.overall_baseline,
        candidate=comparison.overall_candidate,
        matched_cases=matched,
        slices=tuple(slice_decisions),
        exploratory=exploratory,
    )


def _gate_slice(policy: RegressionPolicy, slice_: SliceComparison) -> SliceDecision:
    baseline = slice_.baseline.value
    candidate = slice_.candidate.value
    key, value, support = slice_.key, slice_.value, slice_.matched
    if (
        support < policy.min_slice_support
        or baseline is None
        or candidate is None
        or not slice_.expected
        or support / slice_.expected < policy.min_coverage
    ):
        return SliceDecision(key, value, RegressionOutcome.INSUFFICIENT, None, support)
    delta = float(candidate) - float(baseline)
    if policy.signed_delta(float(baseline), float(candidate)) < -policy.tolerance:
        return SliceDecision(key, value, RegressionOutcome.FAIL, delta, support)
    return SliceDecision(key, value, RegressionOutcome.PASS, delta, support)


__all__ = [
    "RegressionComparison",
    "RegressionDecision",
    "RegressionOutcome",
    "RegressionPolicy",
    "SliceComparison",
    "SliceDecision",
    "TestAccessManifest",
    "evaluate_regression",
    "regression_comparison",
]
