
from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

from lmpool.errors import (
    BackendError,
    BackendExhaustedError,
    FailureKind,
    LMPoolError,
    ModelUnavailableError,
)
from lmpool.execution.failures import classify_failure
from lmpool_resilience.retry import RetryPolicy
from lmpool_resilience.retry import retry_with_failover as _retry_with_failover

T = TypeVar("T")
R = TypeVar("R")

__all__ = ["RetryExhaustedError", "RetryPolicy", "retry_with_failover"]


class RetryExhaustedError(BackendExhaustedError):
    def __init__(self, message: str, failures: Sequence[BaseException]) -> None:
        super().__init__(message)
        self.failures = tuple(failures)


def _normalize(operation_name: str, exc: Exception) -> BaseException:
    if isinstance(exc, LMPoolError):
        return exc
    normalized = BackendError(
        f"{operation_name} failed: {exc}", classification=FailureKind.TRANSIENT
    )
    normalized.__cause__ = exc
    return normalized


def _describe_failure(failure: BaseException) -> str:
    cause = failure
    seen: set[int] = set()
    while isinstance(cause, LMPoolError):
        if id(cause) in seen:
            return f"{type(failure).__name__} (cyclic cause; details retained in failures)"
        seen.add(id(cause))
        if cause.__cause__ is None:
            return f"{type(failure).__name__}: {failure}"
        cause = cause.__cause__
    return (
        f"{type(failure).__name__} caused by {type(cause).__name__} (details retained in failures)"
    )


async def retry_with_failover(
    candidates: Sequence[T],
    call: Callable[[T, int], Awaitable[R]],
    *,
    policy: RetryPolicy | None = None,
    operation_name: str = "backend call",
) -> R:
    return await _retry_with_failover(
        candidates,
        call,
        policy=policy,
        operation_name=operation_name,
        classify=classify_failure,
        normalize=_normalize,
        describe_failure=_describe_failure,
        stop_candidate_types=(ModelUnavailableError,),
        exhausted_error=RetryExhaustedError,
    )
