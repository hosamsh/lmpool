
from __future__ import annotations

from lmpool.errors import (
    CapacityTimeoutError,
    FailureKind,
    ModelFitError,
    RejectedResultError,
    StructuredOutputError,
)
from lmpool_resilience.classify import build_classifier

_LADDER = (
    (RejectedResultError, FailureKind.REJECTED),
    (StructuredOutputError, FailureKind.STRUCTURAL),
    (ModelFitError, FailureKind.STRUCTURAL),
    (CapacityTimeoutError, FailureKind.TRANSIENT),
)

classify_failure = build_classifier(_LADDER)

__all__ = ["FailureKind", "classify_failure"]
