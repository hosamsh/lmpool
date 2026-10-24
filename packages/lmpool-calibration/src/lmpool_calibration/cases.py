
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from lmpool.serialization import json_value
from lmpool.validation import freeze_mapping, optional_string, required_string
from lmpool_adjudication import ContentReceipt, content_fingerprint

from .errors import CalibrationError
from .schema import ReferenceKind, ReferenceSchema


def _frozen(value: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    return freeze_mapping(value, name, error_cls=CalibrationError)


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    id: str
    group_id: str
    schema: ReferenceSchema
    input_hash: str
    candidates: tuple[ContentReceipt, ...] = ()
    slices: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required_string(self.id, "case.id", error_cls=CalibrationError)
        required_string(self.group_id, "case.group_id", error_cls=CalibrationError)
        if not isinstance(self.schema, ReferenceSchema):
            raise CalibrationError("case.schema must be a ReferenceSchema")
        if (
            not isinstance(self.input_hash, str)
            or len(self.input_hash) != 64
            or any(char not in "0123456789abcdef" for char in self.input_hash)
        ):
            raise CalibrationError("case.input_hash must be a SHA-256 hex digest")
        candidates = tuple(self.candidates)
        if any(not isinstance(receipt, ContentReceipt) for receipt in candidates):
            raise CalibrationError("case.candidates must be ContentReceipt values")
        if len({receipt.id for receipt in candidates}) != len(candidates):
            raise CalibrationError("case candidate ids must be unique")
        if self.schema.kind is ReferenceKind.PAIRWISE and len(candidates) != 2:
            raise CalibrationError("a pairwise case binds exactly two candidate receipts")
        object.__setattr__(self, "candidates", candidates)
        slices = {
            required_string(key, "slice key", error_cls=CalibrationError): required_string(
                value, "slice value", error_cls=CalibrationError
            )
            for key, value in dict(self.slices).items()
        }
        object.__setattr__(self, "slices", _frozen(slices, "case.slices"))
        object.__setattr__(self, "metadata", _frozen(self.metadata, "case.metadata"))

    @classmethod
    def from_content(
        cls,
        *,
        id: str,
        group_id: str,
        schema: ReferenceSchema,
        task: str,
        candidates: Mapping[str, str] | None = None,
        slices: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> BenchmarkCase:
        receipts = tuple(
            ContentReceipt.of(candidate_id, content)
            for candidate_id, content in (candidates or {}).items()
        )
        return cls(
            id=id,
            group_id=group_id,
            schema=schema,
            input_hash=content_fingerprint(task),
            candidates=receipts,
            slices=slices or {},
            metadata=metadata or {},
        )

    def candidate_order(self) -> tuple[str, ...]:
        return tuple(receipt.id for receipt in self.candidates)

    def content_key(self) -> tuple[Any, ...]:
        return (self.input_hash, tuple(sorted(r.content_hash for r in self.candidates)))

    def document(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "group_id": self.group_id,
            "schema": self.schema.document(),
            "input_hash": self.input_hash,
            "candidates": [receipt.document() for receipt in self.candidates],
            "slices": dict(self.slices),
            "metadata": json_value(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class HumanJudgment:
    case_id: str
    rater_id: str
    dimension: str = "overall"
    label: str | None = None
    score: Decimal | None = None
    unjudgeable: bool = False
    reason: str = ""
    annotation_revision: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required_string(self.case_id, "judgment.case_id", error_cls=CalibrationError)
        required_string(self.rater_id, "judgment.rater_id", error_cls=CalibrationError)
        required_string(self.dimension, "judgment.dimension", error_cls=CalibrationError)
        if not isinstance(self.unjudgeable, bool):
            raise CalibrationError("judgment.unjudgeable must be a boolean")
        if self.unjudgeable:
            if self.label is not None or self.score is not None:
                raise CalibrationError("an unjudgeable judgment carries no label or score")
        else:
            if (self.label is None) == (self.score is None):
                raise CalibrationError("a usable judgment carries exactly one of label or score")
            if self.label is not None:
                required_string(self.label, "judgment.label", error_cls=CalibrationError)
            if self.score is not None and not isinstance(self.score, Decimal):
                raise CalibrationError("judgment.score must be a Decimal")
        if not isinstance(self.reason, str):
            raise CalibrationError("judgment.reason must be a string")
        optional_string(
            self.annotation_revision, "judgment.annotation_revision", error_cls=CalibrationError
        )
        object.__setattr__(self, "provenance", _frozen(self.provenance, "judgment.provenance"))
        object.__setattr__(self, "metadata", _frozen(self.metadata, "judgment.metadata"))

    @property
    def usable(self) -> bool:
        return not self.unjudgeable

    def validate_against(self, schema: ReferenceSchema) -> None:
        if self.dimension != schema.dimension:
            raise CalibrationError(
                f"judgment dimension {self.dimension!r} does not match schema {schema.dimension!r}"
            )
        if self.unjudgeable:
            return
        if schema.kind is ReferenceKind.NUMERIC:
            if self.score is None:
                raise CalibrationError("numeric schema requires a numeric score")
            assert schema.numeric_scale is not None
            low, high = schema.numeric_scale
            if not low <= self.score <= high:
                raise CalibrationError("numeric judgment falls outside the declared scale")
        else:
            if self.label is None:
                raise CalibrationError(f"{schema.kind.value} schema requires a categorical label")
            if not schema.valid_label(self.label):
                raise CalibrationError(
                    f"label {self.label!r} is not a declared {schema.kind.value} class"
                )

    def observation(self) -> str | Decimal:
        if self.score is not None:
            return self.score
        assert self.label is not None
        return self.label

    def document(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "rater_id": self.rater_id,
            "dimension": self.dimension,
            "label": self.label,
            "score": None if self.score is None else str(self.score),
            "unjudgeable": self.unjudgeable,
            "reason": self.reason,
            "annotation_revision": self.annotation_revision,
            "provenance": json_value(self.provenance),
            "metadata": json_value(self.metadata),
        }


__all__ = ["BenchmarkCase", "HumanJudgment"]
