
from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Literal

from lmpool_resilience.logging import get_logger
from lmpool_resilience.policy_values import (
    exponential_delay,
    finite_number,
    positive_integer,
    unit_random,
)
from lmpool_resilience.types import FailureKind

logger = get_logger("health")

HealthAction = Literal["noop", "cooldown", "eject"]

PROBE_RETRY_SECONDS = 0.1

__all__ = [
    "PROBE_RETRY_SECONDS",
    "Admission",
    "CircuitBreakerPolicy",
    "HealthAction",
    "HealthDecision",
    "HealthRegistry",
    "HealthStatus",
    "ModelHealthState",
]


@dataclass(frozen=True, slots=True)
class CircuitBreakerPolicy:
    transient_threshold: int = 3
    base_cooldown_seconds: float = 5.0
    backoff_factor: float = 2.0
    max_cooldown_seconds: float = 300.0
    max_trips_before_eject: int = 3
    structural_failures_before_eject: int = 2
    rejects_before_eject: int = 2
    successes_to_close: int = 3
    jitter_ratio: float = 0.0
    rng: Callable[[], float] | None = None
    ejection_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "transient_threshold",
            "max_trips_before_eject",
            "structural_failures_before_eject",
            "rejects_before_eject",
            "successes_to_close",
        ):
            positive_integer(getattr(self, name), name)
        for name in ("base_cooldown_seconds", "max_cooldown_seconds", "jitter_ratio"):
            finite_number(getattr(self, name), name)
        finite_number(self.backoff_factor, "backoff_factor", minimum=1)
        if self.ejection_seconds is not None:
            finite_number(self.ejection_seconds, "ejection_seconds")
        if self.rng is not None and not callable(self.rng):
            raise ValueError("rng must be callable")
        if self.transient_threshold < 1:
            raise ValueError("transient_threshold must be at least 1")
        if self.base_cooldown_seconds < 0:
            raise ValueError("base_cooldown_seconds cannot be negative")
        if self.backoff_factor < 1:
            raise ValueError("backoff_factor must be at least 1")
        if self.max_cooldown_seconds < self.base_cooldown_seconds:
            raise ValueError("max_cooldown_seconds must be >= base_cooldown_seconds")
        if self.max_trips_before_eject < 1:
            raise ValueError("max_trips_before_eject must be at least 1")
        if self.structural_failures_before_eject < 1:
            raise ValueError("structural_failures_before_eject must be at least 1")
        if self.rejects_before_eject < 1:
            raise ValueError("rejects_before_eject must be at least 1")
        if self.successes_to_close < 1:
            raise ValueError("successes_to_close must be at least 1")
        if not 0 <= self.jitter_ratio < 1:
            raise ValueError("jitter_ratio must be in [0, 1)")
        if self.ejection_seconds is not None and self.ejection_seconds <= 0:
            raise ValueError("ejection_seconds must be positive when set")


@dataclass(frozen=True, slots=True)
class HealthDecision:
    model_name: str
    kind: FailureKind
    action: HealthAction
    cooldown_seconds: float | None = None
    trips: int = 0
    failure_count: int = 0
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class Admission:
    allowed: bool
    probe: bool = False


@dataclass(frozen=True, slots=True)
class HealthStatus:
    model_name: str
    available: bool
    ejected: bool
    half_open: bool
    probe_in_flight: bool
    cooldown_remaining: float | None
    trips: int
    transient_failures: int
    consecutive_successes: int

    @property
    def retry_after_seconds(self) -> float | None:
        if self.available or self.ejected:
            return None
        if self.cooldown_remaining is not None:
            return self.cooldown_remaining
        return PROBE_RETRY_SECONDS


@dataclass(slots=True)
class ModelHealthState:
    policy: CircuitBreakerPolicy = field(default_factory=CircuitBreakerPolicy)
    transient_failures: int = 0
    structural_failures: int = 0
    rejects: int = 0
    trips: int = 0
    consecutive_successes: int = 0
    cooldown_until: float | None = None
    probe_in_flight: bool = False
    ejected: bool = False
    ejected_reason: str | None = None
    ejected_until: float | None = None

    def _now(self, now: float | None) -> float:
        return time.monotonic() if now is None else now

    def _ejection_active(self, now: float) -> bool:
        if not self.ejected:
            return False
        return self.ejected_until is None or now < self.ejected_until

    def is_half_open(self, now: float | None = None) -> bool:
        current = self._now(now)
        if self.ejected:
            return not self._ejection_active(current)
        if self.cooldown_until is None:
            return False
        return current >= self.cooldown_until

    def is_available(self, now: float | None = None) -> bool:
        current = self._now(now)
        if self._ejection_active(current):
            return False
        if self.ejected:
            return not self.probe_in_flight
        if self.cooldown_until is None:
            return True
        if current < self.cooldown_until:
            return False
        return not self.probe_in_flight

    def try_admit(self, now: float | None = None) -> Admission:
        current = self._now(now)
        if self._ejection_active(current):
            return Admission(allowed=False)
        if self.ejected:
            if self.probe_in_flight:
                return Admission(allowed=False)
            self.probe_in_flight = True
            return Admission(allowed=True, probe=True)
        if self.cooldown_until is None:
            return Admission(allowed=True)
        if current < self.cooldown_until:
            return Admission(allowed=False)
        if self.probe_in_flight:
            return Admission(allowed=False)
        self.probe_in_flight = True
        return Admission(allowed=True, probe=True)

    def release_probe(self) -> None:
        self.probe_in_flight = False

    def cooldown_remaining(self, now: float | None = None) -> float | None:
        if self.cooldown_until is None:
            return None
        remaining = self.cooldown_until - self._now(now)
        return remaining if remaining > 0 else None

    def ejection_remaining(self, now: float | None = None) -> float | None:
        current = self._now(now)
        if not self._ejection_active(current) or self.ejected_until is None:
            return None
        return self.ejected_until - current

    def status(self, model_name: str, now: float | None = None) -> HealthStatus:
        current = self._now(now)
        return HealthStatus(
            model_name=model_name,
            available=self.is_available(current),
            ejected=self._ejection_active(current),
            half_open=self.is_half_open(current),
            probe_in_flight=self.probe_in_flight,
            cooldown_remaining=self.cooldown_remaining(current),
            trips=self.trips,
            transient_failures=self.transient_failures,
            consecutive_successes=self.consecutive_successes,
        )

    def record_success(self, now: float | None = None) -> None:
        self.probe_in_flight = False
        self.cooldown_until = None
        self.ejected = False
        self.ejected_until = None
        self.transient_failures = 0
        self.consecutive_successes += 1
        if self.consecutive_successes < self.policy.successes_to_close:
            return
        self.consecutive_successes = 0
        if self.trips > 0:
            self.trips -= 1
        self.structural_failures = 0
        self.rejects = 0

    def record_failure(
        self,
        kind: FailureKind,
        now: float | None = None,
        *,
        reason: str | None = None,
        retry_after: float | None = None,
    ) -> HealthDecision:
        if retry_after is not None:
            finite_number(retry_after, "retry_after")
        current = self._now(now)
        if self._ejection_active(current):
            return self._decision(kind, "eject", reason=self.ejected_reason)
        recovering = self.is_half_open(current)
        self.consecutive_successes = 0

        if kind is FailureKind.STRUCTURAL:
            self.structural_failures += 1
            if self.structural_failures >= self.policy.structural_failures_before_eject:
                return self._eject(current, kind, reason or "structural failure")
            return self._cooldown(current, self.structural_failures, kind, reason, retry_after)

        if kind is FailureKind.REJECTED:
            self.rejects += 1
            if self.rejects >= self.policy.rejects_before_eject:
                return self._eject(current, kind, reason or "repeated rejected results")
            return self._cooldown(current, self.rejects, kind, reason, retry_after)

        self.transient_failures += 1
        if recovering or self.transient_failures >= self.policy.transient_threshold:
            return self._trip(current, kind, reason, retry_after)
        return self._decision(kind, "noop", reason=reason)

    def _trip(
        self,
        now: float,
        kind: FailureKind,
        reason: str | None,
        retry_after: float | None = None,
    ) -> HealthDecision:
        self.trips += 1
        self.transient_failures = 0
        if self.trips > self.policy.max_trips_before_eject:
            return self._eject(now, kind, reason or "exceeded cooldown trip limit")
        return self._open(now, self.trips, kind, reason, retry_after)

    def _cooldown(
        self,
        now: float,
        escalation: int,
        kind: FailureKind,
        reason: str | None,
        retry_after: float | None = None,
    ) -> HealthDecision:
        return self._open(now, escalation, kind, reason, retry_after)

    def _open(
        self,
        now: float,
        escalation: int,
        kind: FailureKind,
        reason: str | None,
        retry_after: float | None = None,
    ) -> HealthDecision:
        cooldown = min(
            exponential_delay(
                self.policy.base_cooldown_seconds, self.policy.backoff_factor, escalation - 1
            ),
            self.policy.max_cooldown_seconds,
        )
        if self.policy.jitter_ratio > 0:
            uniform = unit_random(
                self.policy.rng() if self.policy.rng is not None else random.random()
            )
            cooldown = min(
                cooldown * (1 - self.policy.jitter_ratio + 2 * self.policy.jitter_ratio * uniform),
                self.policy.max_cooldown_seconds,
            )
        if retry_after is not None and retry_after > cooldown:
            cooldown = retry_after
        self.cooldown_until = now + cooldown
        self.probe_in_flight = False
        return self._decision(kind, "cooldown", cooldown_seconds=cooldown, reason=reason)

    def _eject(self, now: float, kind: FailureKind, reason: str) -> HealthDecision:
        self.ejected = True
        self.ejected_reason = reason
        self.cooldown_until = None
        self.probe_in_flight = False
        self.ejected_until = (
            None if self.policy.ejection_seconds is None else now + self.policy.ejection_seconds
        )
        return self._decision(kind, "eject", reason=reason)

    def _decision(
        self,
        kind: FailureKind,
        action: HealthAction,
        *,
        cooldown_seconds: float | None = None,
        reason: str | None = None,
    ) -> HealthDecision:
        return HealthDecision(
            model_name="",
            kind=kind,
            action=action,
            cooldown_seconds=cooldown_seconds,
            trips=self.trips,
            failure_count=self.transient_failures,
            reason=reason,
        )


@dataclass(slots=True)
class HealthRegistry:
    policy: CircuitBreakerPolicy = field(default_factory=CircuitBreakerPolicy)
    _states: MutableMapping[str, ModelHealthState] = field(default_factory=dict)

    def state_for(self, model_name: str) -> ModelHealthState:
        state = self._states.get(model_name)
        if state is None:
            state = ModelHealthState(policy=self.policy)
            self._states[model_name] = state
        return state

    def status(self, model_name: str) -> HealthStatus:
        return self.state_for(model_name).status(model_name)

    def is_available(self, model_name: str) -> bool:
        return self.state_for(model_name).is_available()

    def try_admit(self, model_name: str) -> Admission:
        return self.state_for(model_name).try_admit()

    def release_probe(self, model_name: str) -> None:
        self.state_for(model_name).release_probe()

    def cooldown_remaining(self, model_name: str) -> float | None:
        return self.state_for(model_name).cooldown_remaining()

    def record_success(self, model_name: str) -> None:
        self.state_for(model_name).record_success()

    def record_failure(
        self,
        model_name: str,
        kind: FailureKind,
        *,
        reason: str | None = None,
        retry_after: float | None = None,
    ) -> HealthDecision:
        state = self.state_for(model_name)
        decision = state.record_failure(kind, reason=reason, retry_after=retry_after)
        decision = HealthDecision(
            model_name=model_name,
            kind=decision.kind,
            action=decision.action,
            cooldown_seconds=decision.cooldown_seconds,
            trips=decision.trips,
            failure_count=decision.failure_count,
            reason=decision.reason,
        )
        self._log(decision)
        return decision

    def snapshot(self) -> Mapping[str, Mapping[str, object]]:
        return {
            name: {
                "available": state.is_available(),
                "ejected": state._ejection_active(time.monotonic()),
                "ejected_reason": state.ejected_reason,
                "ejected_until": state.ejected_until,
                "trips": state.trips,
                "transient_failures": state.transient_failures,
                "structural_failures": state.structural_failures,
                "rejects": state.rejects,
                "cooldown_remaining": state.cooldown_remaining(),
                "probe_in_flight": state.probe_in_flight,
                "consecutive_successes": state.consecutive_successes,
            }
            for name, state in self._states.items()
        }

    def _log(self, decision: HealthDecision) -> None:
        if decision.action == "eject":
            logger.warning(
                "lmpool.health.ejected",
                extra={
                    "model_name": decision.model_name,
                    "kind": decision.kind.value,
                    "reason": decision.reason,
                    "trips": decision.trips,
                },
            )
        elif decision.action == "cooldown":
            logger.warning(
                "lmpool.health.cooldown",
                extra={
                    "model_name": decision.model_name,
                    "kind": decision.kind.value,
                    "cooldown_seconds": decision.cooldown_seconds,
                    "trips": decision.trips,
                    "reason": decision.reason,
                },
            )
