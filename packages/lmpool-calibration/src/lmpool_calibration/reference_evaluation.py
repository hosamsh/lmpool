
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Self

from lmpool.serialization import canonical_hash, json_value
from lmpool.validation import expect_mapping, freeze_mapping, required_string

from .benchmark import Benchmark
from .cases import HumanJudgment
from .errors import CalibrationError
from .evaluation_spec import EvaluationSpec
from .metrics import (
    cohen_kappa,
    confusion_counts,
    mean_absolute_error,
    root_mean_square_error,
    weighted_kappa,
)
from .report import MetricValue
from .resolution import ResolvedReference
from .schema import ReferenceKind
from .splits import Split


@dataclass(frozen=True, slots=True)
class JudgmentEvidence:
    case_id: str
    judge_id: str
    input_hash: str
    schema_fingerprint: str
    label: str | None = None
    score: Decimal | None = None
    abstain: bool = False
    protocol: str | None = None
    actual_model: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for key in ("case_id", "judge_id", "input_hash", "schema_fingerprint"):
            required_string(getattr(self, key), key, error_cls=CalibrationError)
        HumanJudgment(
            self.case_id,
            self.judge_id,
            label=self.label,
            score=self.score,
            unjudgeable=self.abstain,
        )
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "evidence.metadata", error_cls=CalibrationError),
        )

    def document(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "judge_id": self.judge_id,
            "input_hash": self.input_hash,
            "schema_fingerprint": self.schema_fingerprint,
            "label": self.label,
            "score": None if self.score is None else str(self.score),
            "abstain": self.abstain,
            "protocol": self.protocol,
            "actual_model": self.actual_model,
            "metadata": json_value(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class ReferenceEvaluationSpec:
    split: Split | None = None
    ordinal_weighting: str = "linear"

    def __post_init__(self) -> None:
        if self.split is not None and not isinstance(self.split, Split):
            raise CalibrationError("reference evaluation split must be a Split or None")
        if self.ordinal_weighting not in {"linear", "quadratic"}:
            raise CalibrationError("ordinal_weighting must be linear or quadratic")

    def document(self) -> dict[str, Any]:
        return {
            "split": None if self.split is None else self.split.value,
            "ordinal_weighting": self.ordinal_weighting,
        }

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        data = expect_mapping(value, "reference_evaluation", error_cls=CalibrationError)
        if data.keys() - {"split", "ordinal_weighting"}:
            raise CalibrationError("reference_evaluation contains unsupported fields")
        try:
            split = None if data.get("split") is None else Split(data["split"])
        except (ValueError, TypeError) as exc:
            raise CalibrationError("reference evaluation split must name a declared Split") from exc
        return cls(split=split, ordinal_weighting=data.get("ordinal_weighting", "linear"))

    @classmethod
    def schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "split": EvaluationSpec.schema()["properties"]["split"],
                "ordinal_weighting": {
                    "type": "string",
                    "enum": ["linear", "quadratic"],
                    "default": "linear",
                },
            },
        }


@dataclass(frozen=True, slots=True)
class ReferenceCaseResult:
    prediction: JudgmentEvidence
    reference: ResolvedReference

    def document(self) -> dict[str, Any]:
        return {"prediction": self.prediction.document(), "reference": self.reference.document()}


@dataclass(frozen=True, slots=True)
class ResidualSummary:
    count: int
    mean: float

    def document(self) -> dict[str, Any]:
        return {"count": self.count, "mean": self.mean}


@dataclass(frozen=True, slots=True)
class ReferenceJudgeReport:
    judge_id: str
    schema_fingerprint: str
    kind: ReferenceKind
    observed: int
    usable: int
    abstentions: int
    unresolved: int
    agreement: MetricValue
    confusion: Mapping[str, int]
    cohen_kappa: float | None
    weighted_kappa: float | None
    mae: float | None
    rmse: float | None
    residuals: Mapping[str, ResidualSummary]
    cases: tuple[ReferenceCaseResult, ...]

    def __post_init__(self) -> None:
        for name in ("confusion", "residuals"):
            object.__setattr__(
                self,
                name,
                freeze_mapping(
                    getattr(self, name),
                    name,
                    error_cls=CalibrationError,
                ),
            )

    @property
    def coverage(self) -> MetricValue:
        return MetricValue(
            0, 0, "no expected manifest for offline target observations", known=False
        )

    def summary(self) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "schema_fingerprint": self.schema_fingerprint,
            "kind": self.kind.value,
            "observed": self.observed,
            "usable": self.usable,
            "excluded": {"abstentions": self.abstentions, "unresolved_reference": self.unresolved},
            "coverage": self.coverage.document(),
            "agreement": self.agreement.document(),
            "mae": self.mae,
            "rmse": self.rmse,
        }

    def document(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "abstentions": self.abstentions,
            "confusion": dict(self.confusion),
            "cohen_kappa": self.cohen_kappa,
            "weighted_kappa": self.weighted_kappa,
            "residuals": {level: value.document() for level, value in self.residuals.items()},
            "cases": [case.document() for case in self.cases],
        }


@dataclass(frozen=True, slots=True)
class ReferenceEvaluationReport:
    benchmark_fingerprint: str
    judges: tuple[ReferenceJudgeReport, ...]
    spec: ReferenceEvaluationSpec
    reason: str = ""

    @property
    def usable(self) -> bool:
        return not self.reason

    @property
    def spec_fingerprint(self) -> str:
        return canonical_hash(self.spec.document())

    def summary(self) -> dict[str, Any]:
        return {
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "judges": [judge.summary() for judge in self.judges],
            "reason": self.reason,
            "expected_coverage": "unknown",
            "spec": self.spec.document(),
            "spec_fingerprint": self.spec_fingerprint,
        }

    def document(self) -> dict[str, Any]:
        return {**self.summary(), "judges": [judge.document() for judge in self.judges]}


def evaluate_reference_evidence(
    benchmark: Benchmark,
    evidence: Sequence[JudgmentEvidence],
    *,
    spec: ReferenceEvaluationSpec | None = None,
) -> ReferenceEvaluationReport:
    spec = spec or ReferenceEvaluationSpec()
    cases = {
        case.id: case
        for case in benchmark.cases
        if spec.split is None or benchmark.splits.split_of(case.group_id) is spec.split
    }
    observations: dict[tuple[str, str], JudgmentEvidence] = {}
    grouped: dict[tuple[str, str], list[JudgmentEvidence]] = defaultdict(list)
    for row in evidence:
        case = cases.get(row.case_id)
        if (
            case is None
            or case.input_hash != row.input_hash
            or canonical_hash(case.schema.document()) != row.schema_fingerprint
        ):
            raise CalibrationError("judgment has no matching case/input/schema receipt")
        if case.schema.kind is ReferenceKind.PAIRWISE:
            raise CalibrationError("pairwise judging requires AB/BA BallotEvidence")
        key = (row.case_id, row.judge_id)
        if key in observations:
            if observations[key] != row:
                raise CalibrationError("conflicting duplicate judgment")
            continue
        observations[key] = row
        HumanJudgment(
            row.case_id,
            row.judge_id,
            dimension=case.schema.dimension,
            label=row.label,
            score=row.score,
            unjudgeable=row.abstain,
        ).validate_against(case.schema)
        grouped[(row.judge_id, row.schema_fingerprint)].append(row)
    reports: list[ReferenceJudgeReport] = []
    for (judge, schema_id), rows in sorted(grouped.items()):
        if len({(row.protocol, row.actual_model) for row in rows}) != 1:
            raise CalibrationError("reference evaluation cannot mix protocol/model identities")
        schema = cases[rows[0].case_id].schema
        usable = [
            row for row in rows if not row.abstain and benchmark.reference_for(row.case_id).resolved
        ]
        categorical = (
            [(benchmark.reference_for(row.case_id).label or "", row.label or "") for row in usable]
            if schema.is_categorical
            else []
        )
        numeric = (
            [(benchmark.reference_for(row.case_id).score, row.score) for row in usable]
            if not schema.is_categorical
            else []
        )
        numeric_pairs = [
            (reference, predicted)
            for reference, predicted in numeric
            if reference is not None and predicted is not None
        ]
        residuals: dict[str, list[Decimal]] = defaultdict(list)
        for reference, predicted in numeric_pairs:
            residuals[str(reference)].append(predicted - reference)
        reports.append(
            ReferenceJudgeReport(
                judge_id=judge,
                schema_fingerprint=schema_id,
                kind=schema.kind,
                observed=len(rows),
                usable=len(usable),
                abstentions=sum(row.abstain for row in rows),
                unresolved=sum(not benchmark.reference_for(row.case_id).resolved for row in rows),
                agreement=MetricValue(sum(a == b for a, b in categorical), len(categorical)),
                confusion={
                    f"{a}>{b}": count for (a, b), count in confusion_counts(categorical).items()
                },
                cohen_kappa=cohen_kappa(categorical),
                weighted_kappa=weighted_kappa(
                    categorical, schema.classes, weighting=spec.ordinal_weighting
                )
                if schema.kind is ReferenceKind.ORDINAL
                else None,
                mae=mean_absolute_error(numeric_pairs),
                rmse=root_mean_square_error(numeric_pairs),
                residuals={
                    level: ResidualSummary(len(values), float(sum(values) / len(values)))
                    for level, values in residuals.items()
                },
                cases=tuple(
                    ReferenceCaseResult(row, benchmark.reference_for(row.case_id)) for row in rows
                ),
            )
        )
    return ReferenceEvaluationReport(
        benchmark_fingerprint=benchmark.fingerprint,
        judges=tuple(reports),
        spec=spec,
        reason="" if reports else "no evidence",
    )
