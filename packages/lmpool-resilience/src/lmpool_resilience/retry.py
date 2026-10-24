
from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from lmpool_resilience.classify import Classifier, classify_by_attributes
from lmpool_resilience.policy_values import (
    exponential_delay,
    finite_number,
    positive_integer,
    unit_random,
)
from lmpool_resilience.types import FailureKind

T = TypeVar("T")
R = TypeVar("R")

__all__ = ["RetryExhaustedError", "RetryPolicy", "retry_with_failover"]


class RetryExhaustedError(Exception):
    classification: FailureKind = FailureKind.STRUCTURAL

    def __init__(self, message: str, failures: Sequence[BaseException]) -> None:
        super().__init__(message)
        self.failures = tuple(failures)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 2
    backoff_seconds: float = 0.0
    allow_failover: bool = True
    backoff_multiplier: float = 1.0
    max_backoff_seconds: float | None = None
    jitter_ratio: float = 0.0
    rng: Callable[[], float] | None = None

    def __post_init__(self) -> None:
        positive_integer(self.max_attempts, "max_attempts")
        finite_number(self.backoff_seconds, "backoff_seconds")
        finite_number(self.backoff_multiplier, "backoff_multiplier", minimum=1)
        finite_number(self.jitter_ratio, "jitter_ratio")
        if self.max_backoff_seconds is not None:
            finite_number(self.max_backoff_seconds, "max_backoff_seconds")
        if not isinstance(self.allow_failover, bool):
            raise ValueError("allow_failover must be a boolean")
        if self.rng is not None and not callable(self.rng):
            raise ValueError("rng must be callable")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        if self.backoff_seconds < 0:
            raise ValueError("backoff_seconds cannot be negative.")
        if self.backoff_multiplier < 1:
            raise ValueError("backoff_multiplier must be at least 1.")
        if self.max_backoff_seconds is not None and self.max_backoff_seconds <= 0:
            raise ValueError("max_backoff_seconds must be positive when set.")
        if not 0 <= self.jitter_ratio < 1:
            raise ValueError("jitter_ratio must be in [0, 1).")

    def delay_for(self, attempt: int) -> float:
        positive_integer(attempt, "attempt")
        delay = exponential_delay(self.backoff_seconds, self.backoff_multiplier, attempt - 1)
        if self.jitter_ratio > 0:
            uniform = unit_random(self.rng() if self.rng is not None else random.random())
            delay *= 1 - self.jitter_ratio + 2 * self.jitter_ratio * uniform
        if self.max_backoff_seconds is not None:
            delay = min(delay, self.max_backoff_seconds)
        if not math.isfinite(delay):
            raise ValueError("computed retry delay is non-finite; configure max_backoff_seconds")
        return delay


async def retry_with_failover(
    candidates: Sequence[T],
    call: Callable[[T, int], Awaitable[R]],
    *,
    policy: RetryPolicy | None = None,
    operation_name: str = "backend call",
    classify: Classifier | None = None,
    normalize: Callable[[str, Exception], BaseException] | None = None,
    describe_failure: Callable[[BaseException], str] | None = None,
    stop_candidate_types: tuple[type[BaseException], ...] = (),
    exhausted_error: Callable[[str, Sequence[BaseException]], Exception] | None = None,
) -> R:
    retry_policy = policy or RetryPolicy()
    classify_failure = classify or classify_by_attributes
    exhausted: Callable[[str, Sequence[BaseException]], Exception] = (
        exhausted_error or RetryExhaustedError
    )
    selected = candidates if retry_policy.allow_failover else candidates[:1]
    if not selected:
        raise exhausted(
            f"{operation_name} has no retry or failover candidates.",
            (),
        )

    failures: list[BaseException] = []
    attempt_counts: list[int] = []
    for candidate in selected:
        attempt_counts.append(0)
        for attempt in range(1, retry_policy.max_attempts + 1):
            attempt_counts[-1] += 1
            try:
                return await call(candidate, attempt)
            except Exception as exc:
                normalized: BaseException = (
                    normalize(operation_name, exc) if normalize is not None else exc
                )
                failures.append(normalized)
                kind = classify_failure(normalized)
                stop = any(isinstance(normalized, kind_type) for kind_type in stop_candidate_types)
                if (
                    stop
                    or kind is not FailureKind.TRANSIENT
                    or attempt >= retry_policy.max_attempts
                ):
                    break
                delay = retry_policy.delay_for(attempt)
                retry_after = getattr(normalized, "retry_after", None)
                if (
                    not isinstance(retry_after, bool)
                    and isinstance(retry_after, (int, float))
                    and math.isfinite(retry_after)
                    and retry_after > delay
                ):
                    delay = float(retry_after)
                await _sleep(delay)

    attempts = sum(attempt_counts)
    last_failure = failures[-1]
    description = (
        type(last_failure).__name__ if describe_failure is None else describe_failure(last_failure)
    )
    raise exhausted(
        f"{operation_name} exhausted {len(selected)} "
        f"{'candidate' if len(selected) == 1 else 'candidates'} after {attempts} "
        f"{'attempt' if attempts == 1 else 'attempts'} "
        f"(attempts per candidate: {', '.join(map(str, attempt_counts))}). "
        f"Last failure: {description}",
        failures,
    )


async def _sleep(seconds: float) -> None:
    if seconds > 0:
        await asyncio.sleep(seconds)
