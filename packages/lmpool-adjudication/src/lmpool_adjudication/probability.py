
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lmpool.errors import ConfigurationError
from lmpool.serialization import canonical_hash

from .models import PresentationOrder, Verdict

PAIRWISE_PROBABILITY_CLASSES: tuple[str, ...] = ("candidate_a", "candidate_b", "tie")
_IMPLEMENTED_VERSIONS: tuple[str, ...] = ("pairwise-probability-1",)

PROBABILITY_CONTRACT_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "version": {"enum": list(_IMPLEMENTED_VERSIONS)},
        "classes": {
            "type": "array",
            "const": list(PAIRWISE_PROBABILITY_CLASSES),
        },
        "sum_tolerance": {"type": "number", "minimum": 0},
        "require_verdict_argmax": {"type": "boolean"},
    },
    "additionalProperties": False,
}

_CONTRACT_KEYS = frozenset(PROBABILITY_CONTRACT_SCHEMA["properties"])


def _finite_unit(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigurationError(f"{name} must be finite")
    if not 0.0 <= number <= 1.0:
        raise ConfigurationError(f"{name} must lie within [0, 1]")
    return number


@dataclass(frozen=True, slots=True)
class PairwiseProbability:
    p_a: float
    p_b: float
    p_tie: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "p_a", _finite_unit(self.p_a, "p_a"))
        object.__setattr__(self, "p_b", _finite_unit(self.p_b, "p_b"))
        object.__setattr__(self, "p_tie", _finite_unit(self.p_tie, "p_tie"))

    @property
    def total(self) -> float:
        return self.p_a + self.p_b + self.p_tie

    def canonical(self, order: PresentationOrder) -> PairwiseProbability:
        if order is PresentationOrder.BA:
            return PairwiseProbability(self.p_b, self.p_a, self.p_tie)
        return self

    @property
    def argmax_class(self) -> str:
        values = {"candidate_a": self.p_a, "candidate_b": self.p_b, "tie": self.p_tie}
        return max(values, key=lambda key: values[key])

    def document(self) -> dict[str, float]:
        return {"candidate_a": self.p_a, "candidate_b": self.p_b, "tie": self.p_tie}

    @classmethod
    def from_document(cls, data: Mapping[str, Any]) -> PairwiseProbability:
        if not isinstance(data, Mapping):
            raise ConfigurationError("probabilities must be a mapping")
        missing = set(PAIRWISE_PROBABILITY_CLASSES) - set(data)
        if missing:
            raise ConfigurationError(f"probabilities missing classes: {sorted(missing)}")
        return cls(data["candidate_a"], data["candidate_b"], data["tie"])


_VERDICT_CLASS = {
    Verdict.A: "candidate_a",
    Verdict.B: "candidate_b",
    Verdict.TIE: "tie",
}


@dataclass(frozen=True, slots=True)
class ProbabilityContract:
    version: str = _IMPLEMENTED_VERSIONS[0]
    sum_tolerance: float = 1e-6
    require_verdict_argmax: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or self.version not in _IMPLEMENTED_VERSIONS:
            raise ConfigurationError(
                f"probability.version {self.version!r} is not implemented; supported: "
                + ", ".join(_IMPLEMENTED_VERSIONS)
            )
        if (
            isinstance(self.sum_tolerance, bool)
            or not isinstance(self.sum_tolerance, (int, float))
            or not math.isfinite(self.sum_tolerance)
            or self.sum_tolerance < 0
        ):
            raise ConfigurationError("probability.sum_tolerance must be a non-negative number")
        object.__setattr__(self, "sum_tolerance", float(self.sum_tolerance))
        if not isinstance(self.require_verdict_argmax, bool):
            raise ConfigurationError("probability.require_verdict_argmax must be a boolean")

    def document(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "classes": list(PAIRWISE_PROBABILITY_CLASSES),
            "sum_tolerance": self.sum_tolerance,
            "require_verdict_argmax": self.require_verdict_argmax,
        }

    @property
    def identity(self) -> str:
        return canonical_hash(self.document())

    @classmethod
    def from_document(cls, data: Mapping[str, Any]) -> ProbabilityContract:
        if not isinstance(data, Mapping):
            raise ConfigurationError("probability contract must be a mapping")
        unknown = sorted(str(key) for key in data if key not in _CONTRACT_KEYS)
        if unknown:
            raise ConfigurationError(
                "probability contract has unknown settings: " + ", ".join(unknown)
            )
        classes = data.get("classes", list(PAIRWISE_PROBABILITY_CLASSES))
        if (
            isinstance(classes, (str, bytes))
            or not isinstance(classes, Sequence)
            or tuple(classes) != PAIRWISE_PROBABILITY_CLASSES
        ):
            raise ConfigurationError(
                "probability.classes must be exactly " + ", ".join(PAIRWISE_PROBABILITY_CLASSES)
            )
        return cls(
            **{
                key: data[key]
                for key in ("version", "sum_tolerance", "require_verdict_argmax")
                if key in data
            }
        )

    def validate(self, probability: PairwiseProbability, verdict: Verdict | None) -> None:
        if abs(probability.total - 1.0) > self.sum_tolerance:
            raise ConfigurationError(
                f"probabilities must sum to 1 within the declared tolerance {self.sum_tolerance:g}"
            )
        if (
            self.require_verdict_argmax
            and verdict in _VERDICT_CLASS
            and probability.argmax_class != _VERDICT_CLASS[verdict]
        ):
            raise ConfigurationError("verdict must match the maximum probability class")


__all__ = [
    "PAIRWISE_PROBABILITY_CLASSES",
    "PROBABILITY_CONTRACT_SCHEMA",
    "PairwiseProbability",
    "ProbabilityContract",
]
