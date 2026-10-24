
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum


class PolicyObjective(StrEnum):
    BALANCED = "balanced"
    CHEAPEST = "cheapest"
    FASTEST = "fastest"
    ROUND_ROBIN = "round_robin"


UNKNOWN_LATENCY_SCORE = 0.5

FAILURE_PENALTY_SATURATION = 10.0


@dataclass(frozen=True, slots=True)
class ObjectiveWeights:
    cost: float
    capacity: float
    load: float
    latency: float
    quality: float
    health: float
    failure_penalty: float


OBJECTIVE_WEIGHTS: dict[PolicyObjective, ObjectiveWeights] = {
    PolicyObjective.CHEAPEST: ObjectiveWeights(
        cost=1.0, capacity=0.0, load=0.0, latency=0.0, quality=0.0, health=0.0, failure_penalty=0.0
    ),
    PolicyObjective.FASTEST: ObjectiveWeights(
        cost=0.0,
        capacity=0.40,
        load=0.30,
        latency=0.20,
        quality=0.0,
        health=0.10,
        failure_penalty=0.20,
    ),
    PolicyObjective.BALANCED: ObjectiveWeights(
        cost=0.30,
        capacity=0.20,
        load=0.15,
        latency=0.10,
        quality=0.20,
        health=0.05,
        failure_penalty=0.15,
    ),
    PolicyObjective.ROUND_ROBIN: ObjectiveWeights(
        cost=0.0,
        capacity=0.0,
        load=0.0,
        latency=0.0,
        quality=0.0,
        health=0.15,
        failure_penalty=0.30,
    ),
}


@dataclass(frozen=True, slots=True)
class AssignmentScore:
    score: float


def cost_score(estimated_cost: Decimal) -> float:
    cost = float(max(Decimal("0"), estimated_cost))
    return 1.0 / (1.0 + cost)


def latency_score(latency_seconds: float | None) -> float:
    if latency_seconds is None:
        return UNKNOWN_LATENCY_SCORE
    if latency_seconds <= 0:
        return 1.0
    return 1.0 / (1.0 + latency_seconds)


def failure_penalty(transient_failures: int, trips: int) -> float:
    weighted = transient_failures + trips * FAILURE_PENALTY_SATURATION / 2.0
    return min(1.0, weighted / FAILURE_PENALTY_SATURATION)


def combine(
    objective: PolicyObjective,
    *,
    cost: float,
    capacity: float,
    load: float,
    latency: float,
    quality: float,
    health: float,
    failures: float,
) -> float:
    weights = OBJECTIVE_WEIGHTS[objective]
    return (
        cost * weights.cost
        + capacity * weights.capacity
        + load * weights.load
        + latency * weights.latency
        + quality * weights.quality
        + health * weights.health
        - failures * weights.failure_penalty
    )


def static_score(
    *,
    objective: PolicyObjective,
    estimated_cost: Decimal,
    model_quality: float = 1.0,
) -> float:
    return combine(
        objective,
        cost=cost_score(estimated_cost),
        capacity=1.0,
        load=1.0,
        latency=UNKNOWN_LATENCY_SCORE,
        quality=max(0.0, float(model_quality)),
        health=1.0,
        failures=0.0,
    )


__all__ = [
    "FAILURE_PENALTY_SATURATION",
    "OBJECTIVE_WEIGHTS",
    "UNKNOWN_LATENCY_SCORE",
    "AssignmentScore",
    "ObjectiveWeights",
    "PolicyObjective",
    "combine",
    "cost_score",
    "failure_penalty",
    "latency_score",
    "static_score",
]
