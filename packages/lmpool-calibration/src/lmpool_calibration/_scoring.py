
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class ProbabilityScore:
    value: float | None
    status: Literal["ok", "undefined", "infinite"]
    count: int
    reason: str = ""

    def document(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "status": self.status,
            "count": self.count,
            "reason": self.reason,
        }


def multiclass_squared_error(distribution: Sequence[float], target: int) -> float:
    return sum(
        (probability - float(index == target)) ** 2
        for index, probability in enumerate(distribution)
    )


def binary_squared_error(probability: float, outcome: float) -> float:
    return (probability - outcome) ** 2


def negative_log_probability(probability: float) -> float:
    return math.inf if probability <= 0 else -math.log(probability)


def weighted_mean(
    observations: Iterable[tuple[float, float]],
    *,
    empty_reason: str = "no probability observations",
) -> ProbabilityScore:
    rows = tuple(observations)
    total_weight = sum(weight for _loss, weight in rows)
    if total_weight <= 0:
        return ProbabilityScore(None, "undefined", 0, empty_reason)
    total = sum(loss * weight for loss, weight in rows if weight > 0)
    if not math.isfinite(total):
        return ProbabilityScore(
            None, "infinite", len(rows), "impossible event without a clipping policy"
        )
    return ProbabilityScore(total / total_weight, "ok", len(rows))
