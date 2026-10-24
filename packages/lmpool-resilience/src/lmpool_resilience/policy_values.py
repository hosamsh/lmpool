
from __future__ import annotations

import math


def positive_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def finite_number(value: object, name: str, *, minimum: float = 0.0) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        valid = math.isfinite(value) and value >= minimum
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite and at least {minimum}")


def unit_random(value: object) -> float:
    finite_number(value, "rng result")
    if not isinstance(value, (int, float)) or value > 1:
        raise ValueError("rng result must lie within [0, 1]")
    return float(value)


def exponential_delay(base: float, multiplier: float, exponent: int) -> float:
    if base == 0:
        return 0.0
    try:
        return float(base) * math.pow(float(multiplier), exponent)
    except OverflowError:
        return math.inf
