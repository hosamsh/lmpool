
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import Any

from lmpool.serialization import json_value
from lmpool.validation import freeze_mapping, optional_string, require_positive_int, required_string

from .cases import HumanJudgment
from .errors import CalibrationError
from .schema import ReferenceKind, ReferenceSchema


class ResolutionMethod(StrEnum):
    UNANIMOUS = "unanimous"
    MAJORITY = "majority"
    SELECTED_RATER = "selected_rater"
    ADJUDICATED = "adjudicated"


class ReferenceStatus(StrEnum):
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class ReferencePolicy:
    method: ResolutionMethod = ResolutionMethod.UNANIMOUS
    min_support: int = 1
    rater_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.method, ResolutionMethod):
            raise CalibrationError("policy.method must be a ResolutionMethod")
        require_positive_int(self.min_support, "policy.min_support", error_cls=CalibrationError)
        optional_string(self.rater_id, "policy.rater_id", error_cls=CalibrationError)
        if self.method is ResolutionMethod.SELECTED_RATER and self.rater_id is None:
            raise CalibrationError("selected_rater policy requires a rater_id")
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "policy.metadata", error_cls=CalibrationError),
        )

    def document(self) -> dict[str, Any]:
        return {
            "method": self.method.value,
            "min_support": self.min_support,
            "rater_id": self.rater_id,
            "metadata": json_value(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class ResolvedReference:
    case_id: str
    dimension: str
    status: ReferenceStatus
    label: str | None
    score: Decimal | None
    support: int
    rater_ids: tuple[str, ...]
    raw_labels: tuple[str, ...]
    unjudgeable_raters: tuple[str, ...]
    reason: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required_string(self.case_id, "reference.case_id", error_cls=CalibrationError)
        required_string(self.dimension, "reference.dimension", error_cls=CalibrationError)
        if not isinstance(self.status, ReferenceStatus):
            raise CalibrationError("reference status must be typed")
        if isinstance(self.support, bool) or not isinstance(self.support, int) or self.support < 0:
            raise CalibrationError("reference support must be a non-negative integer")
        if not isinstance(self.reason, str):
            raise CalibrationError("reference reason must be a string")
        for name in ("rater_ids", "raw_labels", "unjudgeable_raters"):
            values = tuple(getattr(self, name))
            if any(not isinstance(value, str) for value in values):
                raise CalibrationError(f"reference {name} must contain strings")
            object.__setattr__(self, name, values)
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "reference.metadata", error_cls=CalibrationError),
        )
        resolved = self.status is ReferenceStatus.RESOLVED
        if resolved and ((self.label is None) == (self.score is None)):
            raise CalibrationError("a resolved reference carries exactly one label or score")
        if not resolved and (self.label is not None or self.score is not None):
            raise CalibrationError("an unresolved reference carries no label or score")

    @property
    def resolved(self) -> bool:
        return self.status is ReferenceStatus.RESOLVED

    def document(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "dimension": self.dimension,
            "status": self.status.value,
            "label": self.label,
            "score": None if self.score is None else str(self.score),
            "support": self.support,
            "rater_ids": list(self.rater_ids),
            "raw_labels": list(self.raw_labels),
            "unjudgeable_raters": list(self.unjudgeable_raters),
            "reason": self.reason,
            "metadata": json_value(self.metadata),
        }


def _unresolved(
    case_id: str,
    dimension: str,
    raw_labels: tuple[str, ...],
    unjudgeable: tuple[str, ...],
    reason: str,
) -> ResolvedReference:
    return ResolvedReference(
        case_id=case_id,
        dimension=dimension,
        status=ReferenceStatus.UNRESOLVED,
        label=None,
        score=None,
        support=0,
        rater_ids=(),
        raw_labels=raw_labels,
        unjudgeable_raters=unjudgeable,
        reason=reason,
    )


def _resolved(
    case_id: str,
    dimension: str,
    value: str | Decimal,
    support: int,
    rater_ids: tuple[str, ...],
    raw_labels: tuple[str, ...],
    unjudgeable: tuple[str, ...],
) -> ResolvedReference:
    label = value if isinstance(value, str) else None
    score = value if isinstance(value, Decimal) else None
    return ResolvedReference(
        case_id=case_id,
        dimension=dimension,
        status=ReferenceStatus.RESOLVED,
        label=label,
        score=score,
        support=support,
        rater_ids=rater_ids,
        raw_labels=raw_labels,
        unjudgeable_raters=unjudgeable,
        reason=f"resolved by {support} rater(s)",
    )


def resolve_reference(
    schema: ReferenceSchema,
    policy: ReferencePolicy,
    judgments: Sequence[HumanJudgment],
) -> ResolvedReference:
    if not judgments:
        raise CalibrationError("resolve_reference requires at least one judgment")
    case_id = judgments[0].case_id
    for judgment in judgments:
        if judgment.case_id != case_id or judgment.dimension != schema.dimension:
            raise CalibrationError("resolve_reference needs one case and dimension at a time")
        judgment.validate_against(schema)
    if len({judgment.rater_id for judgment in judgments}) != len(judgments):
        raise CalibrationError("a rater may judge a case and dimension at most once")
    usable = tuple(judgment for judgment in judgments if judgment.usable)
    unjudgeable = tuple(sorted(judgment.rater_id for judgment in judgments if not judgment.usable))
    raw_labels = tuple(str(judgment.observation()) for judgment in usable)
    if not usable:
        return _unresolved(
            case_id, schema.dimension, raw_labels, unjudgeable, "no usable human judgments"
        )
    if policy.method is ResolutionMethod.UNANIMOUS:
        return _resolve_unanimous(schema, policy, usable, raw_labels, unjudgeable)
    if policy.method is ResolutionMethod.MAJORITY:
        return _resolve_majority(schema, policy, usable, raw_labels, unjudgeable)
    return _resolve_designated(schema, policy, judgments, usable, raw_labels, unjudgeable)


def _resolve_unanimous(
    schema: ReferenceSchema,
    policy: ReferencePolicy,
    usable: tuple[HumanJudgment, ...],
    raw_labels: tuple[str, ...],
    unjudgeable: tuple[str, ...],
) -> ResolvedReference:
    values = {judgment.observation() for judgment in usable}
    case_id = usable[0].case_id
    if len(values) != 1:
        return _unresolved(case_id, schema.dimension, raw_labels, unjudgeable, "human disagreement")
    if len(usable) < policy.min_support:
        return _unresolved(
            case_id, schema.dimension, raw_labels, unjudgeable, "insufficient human support"
        )
    return _resolved(
        case_id,
        schema.dimension,
        next(iter(values)),
        len(usable),
        tuple(sorted(judgment.rater_id for judgment in usable)),
        raw_labels,
        unjudgeable,
    )


def _resolve_majority(
    schema: ReferenceSchema,
    policy: ReferencePolicy,
    usable: tuple[HumanJudgment, ...],
    raw_labels: tuple[str, ...],
    unjudgeable: tuple[str, ...],
) -> ResolvedReference:
    case_id = usable[0].case_id
    if schema.kind is ReferenceKind.NUMERIC:
        raise CalibrationError("majority resolution is undefined for numeric targets")
    counts = Counter(judgment.label for judgment in usable)
    top = max(counts.values())
    winners = [label for label, count in counts.items() if count == top]
    if len(winners) != 1:
        return _unresolved(
            case_id, schema.dimension, raw_labels, unjudgeable, "tie among human votes"
        )
    if top < policy.min_support:
        return _unresolved(
            case_id, schema.dimension, raw_labels, unjudgeable, "insufficient human support"
        )
    winner = winners[0]
    assert winner is not None
    return _resolved(
        case_id,
        schema.dimension,
        winner,
        top,
        tuple(sorted(j.rater_id for j in usable if j.label == winner)),
        raw_labels,
        unjudgeable,
    )


def _resolve_designated(
    schema: ReferenceSchema,
    policy: ReferencePolicy,
    judgments: Sequence[HumanJudgment],
    usable: tuple[HumanJudgment, ...],
    raw_labels: tuple[str, ...],
    unjudgeable: tuple[str, ...],
) -> ResolvedReference:
    case_id = judgments[0].case_id
    if policy.method is ResolutionMethod.SELECTED_RATER:
        chosen = [j for j in judgments if j.rater_id == policy.rater_id]
        descriptor = f"selected rater {policy.rater_id!r}"
    else:
        chosen = [
            j
            for j in judgments
            if (policy.rater_id is not None and j.rater_id == policy.rater_id)
            or j.provenance.get("adjudicated") is True
        ]
        descriptor = "adjudicated reference"
    if len(chosen) > 1:
        raise CalibrationError(f"{descriptor} matched multiple judgments")
    if not chosen:
        return _unresolved(
            case_id, schema.dimension, raw_labels, unjudgeable, f"{descriptor} missing"
        )
    designated = chosen[0]
    if not designated.usable:
        return _unresolved(
            case_id, schema.dimension, raw_labels, unjudgeable, f"{descriptor} is unjudgeable"
        )
    return _resolved(
        case_id,
        schema.dimension,
        designated.observation(),
        1,
        (designated.rater_id,),
        raw_labels,
        unjudgeable,
    )


__all__ = [
    "ReferencePolicy",
    "ReferenceStatus",
    "ResolutionMethod",
    "ResolvedReference",
    "resolve_reference",
]
