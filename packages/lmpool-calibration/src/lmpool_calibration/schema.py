
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import Any

from lmpool.serialization import json_value
from lmpool.validation import freeze_mapping, required_string

from .errors import CalibrationError

PAIRWISE_LABELS: tuple[str, ...] = ("candidate_a", "candidate_b", "tie")
BOOLEAN_LABELS: tuple[str, ...] = ("false", "true")


class ReferenceKind(StrEnum):
    PAIRWISE = "pairwise"
    BOOLEAN = "boolean"
    NOMINAL = "nominal"
    ORDINAL = "ordinal"
    NUMERIC = "numeric"


class PairwiseLabel(StrEnum):
    CANDIDATE_A = "candidate_a"
    CANDIDATE_B = "candidate_b"
    TIE = "tie"


@dataclass(frozen=True, slots=True)
class ReferenceSchema:
    kind: ReferenceKind
    dimension: str = "overall"
    classes: tuple[str, ...] = ()
    rubric_fingerprint: str | None = None
    numeric_scale: tuple[Decimal, Decimal] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ReferenceKind):
            raise CalibrationError("schema.kind must be a ReferenceKind")
        required_string(self.dimension, "schema.dimension", error_cls=CalibrationError)
        classes = self._resolve_classes()
        object.__setattr__(self, "classes", classes)
        if self.rubric_fingerprint is not None:
            required_string(
                self.rubric_fingerprint, "schema.rubric_fingerprint", error_cls=CalibrationError
            )
        self._validate_numeric_scale()
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "schema.metadata", error_cls=CalibrationError),
        )

    def _resolve_classes(self) -> tuple[str, ...]:
        if self.kind is ReferenceKind.PAIRWISE:
            if self.classes and tuple(self.classes) != PAIRWISE_LABELS:
                raise CalibrationError("pairwise schema classes are fixed to canonical labels")
            return PAIRWISE_LABELS
        if self.kind is ReferenceKind.BOOLEAN:
            if self.classes and tuple(self.classes) != BOOLEAN_LABELS:
                raise CalibrationError("boolean schema classes are fixed to false/true")
            return BOOLEAN_LABELS
        if self.kind is ReferenceKind.NUMERIC:
            if self.classes:
                raise CalibrationError("numeric schema does not declare class labels")
            return ()
        labels = tuple(self.classes)
        if len(labels) < 2 or any(not isinstance(label, str) or not label for label in labels):
            raise CalibrationError(f"{self.kind.value} schema requires >=2 named class labels")
        if len(set(labels)) != len(labels):
            raise CalibrationError("schema class labels must be unique")
        return labels

    def _validate_numeric_scale(self) -> None:
        if self.kind is ReferenceKind.NUMERIC:
            scale = self.numeric_scale
            if (
                not isinstance(scale, tuple)
                or len(scale) != 2
                or not all(isinstance(bound, Decimal) and bound.is_finite() for bound in scale)
                or scale[0] >= scale[1]
            ):
                raise CalibrationError("numeric schema requires an ascending Decimal scale")
        elif self.numeric_scale is not None:
            raise CalibrationError("only a numeric schema may declare a numeric scale")

    @property
    def is_categorical(self) -> bool:
        return self.kind in {
            ReferenceKind.PAIRWISE,
            ReferenceKind.BOOLEAN,
            ReferenceKind.NOMINAL,
            ReferenceKind.ORDINAL,
        }

    def valid_label(self, label: str) -> bool:
        return label in self.classes

    def document(self) -> dict[str, Any]:
        scale = (
            None
            if self.numeric_scale is None
            else [str(self.numeric_scale[0]), str(self.numeric_scale[1])]
        )
        return {
            "kind": self.kind.value,
            "dimension": self.dimension,
            "classes": list(self.classes),
            "rubric_fingerprint": self.rubric_fingerprint,
            "numeric_scale": scale,
            "metadata": json_value(self.metadata),
        }


__all__ = [
    "BOOLEAN_LABELS",
    "PAIRWISE_LABELS",
    "PairwiseLabel",
    "ReferenceKind",
    "ReferenceSchema",
]
