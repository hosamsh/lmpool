
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lmpool.scheduling.capacity import (
        CapacityCheck,
        CapacityReservation,
        CapacitySnapshot,
        CapacityState,
        ModelCapacityState,
    )
    from lmpool.scheduling.policy import AssignmentScore, PolicyObjective, score_assignment
    from lmpool.scheduling.scheduler import (
        ScheduledAssignment,
        ScheduleDecision,
        Scheduler,
    )
    from lmpool.scheduling.token_bucket import (
        BucketReservation,
        BucketSnapshot,
        TokenBucket,
    )

__all__ = [
    "AssignmentScore",
    "BucketReservation",
    "BucketSnapshot",
    "CapacityCheck",
    "CapacityReservation",
    "CapacitySnapshot",
    "CapacityState",
    "ModelCapacityState",
    "PolicyObjective",
    "ScheduleDecision",
    "ScheduledAssignment",
    "Scheduler",
    "TokenBucket",
    "score_assignment",
]


def __getattr__(name: str) -> object:
    if name in {
        "CapacityCheck",
        "CapacityReservation",
        "CapacitySnapshot",
        "CapacityState",
        "ModelCapacityState",
    }:
        module = ".capacity"
    elif name in {"AssignmentScore", "PolicyObjective", "score_assignment"}:
        module = ".policy"
    elif name in {"ScheduledAssignment", "ScheduleDecision", "Scheduler"}:
        module = ".scheduler"
    elif name in {"BucketReservation", "BucketSnapshot", "TokenBucket"}:
        module = ".token_bucket"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module, __name__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
