
from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal

from .errors import CalibrationError

CategoricalPairs = Sequence[tuple[str, str]]
NumericPairs = Sequence[tuple[Decimal, Decimal]]


def exact_matches(pairs: CategoricalPairs) -> int:
    return sum(1 for reference, predicted in pairs if reference == predicted)


def confusion_counts(pairs: CategoricalPairs) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    for reference, predicted in pairs:
        counts[(reference, predicted)] = counts.get((reference, predicted), 0) + 1
    return counts


def cohen_kappa(pairs: CategoricalPairs) -> float | None:
    total = len(pairs)
    if total == 0:
        return None
    labels = sorted({label for pair in pairs for label in pair})
    observed = exact_matches(pairs) / total
    reference_counts = dict.fromkeys(labels, 0)
    predicted_counts = dict.fromkeys(labels, 0)
    for reference, predicted in pairs:
        reference_counts[reference] += 1
        predicted_counts[predicted] += 1
    expected = sum(
        (reference_counts[label] / total) * (predicted_counts[label] / total) for label in labels
    )
    if abs(1.0 - expected) < 1e-12:
        return None
    return (observed - expected) / (1.0 - expected)


def weighted_kappa(
    pairs: CategoricalPairs, order: Sequence[str], *, weighting: str = "linear"
) -> float | None:
    if weighting not in {"linear", "quadratic"}:
        raise CalibrationError("weighted kappa weighting must be linear or quadratic")
    levels = tuple(order)
    if len(set(levels)) != len(levels) or len(levels) < 2:
        raise CalibrationError("weighted kappa needs >=2 unique ordered levels")
    index = {label: position for position, label in enumerate(levels)}
    total = len(pairs)
    if total == 0:
        return None
    size = len(levels)
    span = size - 1
    observed = [[0] * size for _ in range(size)]
    for reference, predicted in pairs:
        if reference not in index or predicted not in index:
            raise CalibrationError("weighted kappa received a label outside the declared order")
        observed[index[reference]][index[predicted]] += 1
    rows = [sum(observed[i]) for i in range(size)]
    cols = [sum(observed[i][j] for i in range(size)) for j in range(size)]

    def weight(i: int, j: int) -> float:
        distance = abs(i - j) / span
        return distance if weighting == "linear" else distance * distance

    numerator = sum(weight(i, j) * observed[i][j] for i in range(size) for j in range(size))
    denominator = sum(
        weight(i, j) * rows[i] * cols[j] / total for i in range(size) for j in range(size)
    )
    if abs(denominator) < 1e-12:
        return None
    return 1.0 - numerator / denominator


def mean_absolute_error(pairs: NumericPairs) -> float | None:
    if not pairs:
        return None
    return float(sum(abs(reference - predicted) for reference, predicted in pairs) / len(pairs))


def root_mean_square_error(pairs: NumericPairs) -> float | None:
    if not pairs:
        return None
    squares = sum(float(reference - predicted) ** 2 for reference, predicted in pairs)
    return math.sqrt(squares / len(pairs))


__all__ = [
    "CategoricalPairs",
    "NumericPairs",
    "cohen_kappa",
    "confusion_counts",
    "exact_matches",
    "mean_absolute_error",
    "root_mean_square_error",
    "weighted_kappa",
]
