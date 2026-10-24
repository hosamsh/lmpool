
from __future__ import annotations

from typing import TYPE_CHECKING

from lmpool.scheduling.capacity import CapacitySnapshot
from lmpool.scoring import (
    AssignmentScore,
    PolicyObjective,
    combine,
    cost_score,
    failure_penalty,
    latency_score,
)

if TYPE_CHECKING:
    from lmpool.execution.health import HealthStatus
    from lmpool.model import PoolPolicy
    from lmpool.planning.plan import ModelAssignment


def score_assignment(
    *,
    policy: PoolPolicy | None,
    assignment: ModelAssignment,
    capacity: CapacitySnapshot,
    health: HealthStatus | None = None,
    model_quality: float = 1.0,
) -> AssignmentScore:
    objective = policy.objective if policy is not None else PolicyObjective.BALANCED
    score = combine(
        objective,
        cost=cost_score(assignment.estimated_cost_cold),
        capacity=_capacity_score(capacity),
        load=1.0 - capacity.load_ratio,
        latency=latency_score(capacity.recent_latency_seconds),
        quality=max(0.0, float(model_quality)),
        health=1.0 if health is None or health.available else 0.0,
        failures=(
            0.0 if health is None else failure_penalty(health.transient_failures, health.trips)
        ),
    )
    return AssignmentScore(score=score)


def _capacity_score(capacity: CapacitySnapshot) -> float:
    token_score = 1.0
    if capacity.token_capacity and capacity.token_available is not None:
        token_score = max(0.0, min(1.0, capacity.token_available / capacity.token_capacity))

    request_score = 1.0
    if capacity.request_capacity and capacity.request_available is not None:
        request_score = max(
            0.0,
            min(1.0, capacity.request_available / capacity.request_capacity),
        )

    return (token_score + request_score + capacity.parallel_available_ratio) / 3.0


__all__ = ["AssignmentScore", "PolicyObjective", "score_assignment"]
