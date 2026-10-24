
from __future__ import annotations

from lmpool.errors import ConfigurationError, LMPoolError

__all__ = [
    "InvalidJobSpecError",
    "JobError",
    "JobNotCompleteError",
    "LeaseConflictError",
    "RestorationUnavailableError",
    "RunNotFoundError",
    "WorkloadEnvelopeError",
]


class JobError(LMPoolError):
    def __init__(self, message: str, *, snapshot: object | None = None) -> None:
        super().__init__(message)
        self.snapshot = snapshot


class JobNotCompleteError(JobError):
    pass


class RunNotFoundError(LMPoolError):
    def __init__(self, run_id: str, message: str | None = None) -> None:
        self.run_id = run_id
        super().__init__(message or f"Unknown run: {run_id}")


class LeaseConflictError(LMPoolError):
    pass


class InvalidJobSpecError(ConfigurationError):
    pass


class WorkloadEnvelopeError(LMPoolError):
    pass


class RestorationUnavailableError(LMPoolError):
    pass
