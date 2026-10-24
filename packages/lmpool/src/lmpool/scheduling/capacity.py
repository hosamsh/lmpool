
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from lmpool.runtime import (
    DEFAULT_INITIAL_FILL,
    LedgerReservation,
    LedgerSnapshot,
    PoolRuntime,
    QuotaKey,
    QuotaLedger,
)
from lmpool.scheduling.token_bucket import BucketReservation

if TYPE_CHECKING:
    from lmpool.model import ModelSpec
    from lmpool.planning.plan import ModelAssignment
    from lmpool.response import Usage


@dataclass(frozen=True, slots=True)
class CapacityReservation:
    model_name: str
    token_reservation: BucketReservation | None
    request_reservation: BucketReservation | None
    reserved_tokens: int


@dataclass(frozen=True, slots=True)
class CapacityCheck:
    available_now: bool
    can_eventually_fit: bool
    wait_seconds: float | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class CapacitySnapshot:
    model_name: str
    active_requests: int
    max_parallel_requests: int
    token_capacity: int | None
    token_available: float | None
    request_capacity: int | None
    request_available: float | None
    recent_latency_seconds: float | None

    @property
    def load_ratio(self) -> float:
        if self.max_parallel_requests <= 0:
            return 1.0
        return min(1.0, self.active_requests / self.max_parallel_requests)

    @property
    def parallel_available_ratio(self) -> float:
        return max(0.0, 1.0 - self.load_ratio)


@dataclass(slots=True)
class ModelCapacityState:
    spec: ModelSpec
    window_seconds: float = 60.0
    clock: Callable[[], float] = time.monotonic
    initial_fill: float = DEFAULT_INITIAL_FILL
    quota: QuotaLedger | None = None
    _recent_latency_seconds: float | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.quota is None:
            self.quota = QuotaLedger(
                QuotaKey.for_model(self.spec),
                self.spec.limits,
                window_seconds=self.window_seconds,
                clock=self.clock,
                initial_fill=self.initial_fill,
            )

    @property
    def model_name(self) -> str:
        return str(self.spec.name)

    @property
    def max_parallel_requests(self) -> int:
        return int(self.spec.limits.max_parallel_requests)

    async def check(self, *, tokens: int, requests: int = 1) -> CapacityCheck:
        ledger_check = await self._ledger.check(tokens=tokens, requests=requests)
        if not ledger_check.slot_available:
            return CapacityCheck(
                available_now=False,
                can_eventually_fit=True,
                wait_seconds=0.0,
                reason="parallel request limit reached",
            )
        waits = [
            wait
            for wait in (ledger_check.token_wait, ledger_check.request_wait)
            if wait is not None
        ]
        if ledger_check.token_wait is None or ledger_check.request_wait is None:
            return CapacityCheck(
                available_now=False,
                can_eventually_fit=False,
                wait_seconds=None,
                reason="request exceeds token or request bucket capacity",
            )
        wait_seconds = max(waits, default=0.0)
        return CapacityCheck(
            available_now=wait_seconds == 0.0,
            can_eventually_fit=True,
            wait_seconds=wait_seconds,
            reason=None if wait_seconds == 0.0 else "bucket capacity unavailable",
        )

    async def reserve(
        self,
        *,
        tokens: int,
        requests: int = 1,
    ) -> CapacityReservation | None:
        reserved = await self._ledger.reserve(tokens=tokens, requests=requests)
        if reserved is None:
            return None
        return CapacityReservation(
            model_name=self.model_name,
            token_reservation=reserved.token,
            request_reservation=reserved.request,
            reserved_tokens=reserved.tokens,
        )

    async def release(
        self,
        reservation: CapacityReservation,
        *,
        actual_tokens: int | None = None,
        release_request_token: bool = False,
    ) -> None:
        if reservation.model_name != self.model_name:
            raise ValueError("reservation belongs to a different model")
        await self._ledger.release(
            LedgerReservation(
                token=reservation.token_reservation,
                request=reservation.request_reservation,
                tokens=reservation.reserved_tokens,
            ),
            actual_tokens=actual_tokens,
            release_request_token=release_request_token,
        )

    async def cancel(self, reservation: CapacityReservation) -> None:
        await self.release(
            reservation,
            actual_tokens=None,
            release_request_token=True,
        )

    async def snapshot(self) -> CapacitySnapshot:
        ledger_snapshot: LedgerSnapshot = await self._ledger.snapshot()
        return CapacitySnapshot(
            model_name=self.model_name,
            active_requests=ledger_snapshot.active_requests,
            max_parallel_requests=ledger_snapshot.max_parallel_requests,
            token_capacity=ledger_snapshot.token_capacity,
            token_available=ledger_snapshot.token_available,
            request_capacity=ledger_snapshot.request_capacity,
            request_available=ledger_snapshot.request_available,
            recent_latency_seconds=self._recent_latency_seconds,
        )

    async def record_latency(self, latency_seconds: float | None) -> None:
        if latency_seconds is None:
            return
        self._recent_latency_seconds = latency_seconds

    @property
    def _ledger(self) -> QuotaLedger:
        assert self.quota is not None
        return self.quota


@dataclass(slots=True)
class CapacityState:
    models: Sequence[ModelSpec]
    window_seconds: float = 60.0
    clock: Callable[[], float] = time.monotonic
    initial_fill: float = DEFAULT_INITIAL_FILL
    runtime: PoolRuntime | None = None
    capacities: Mapping[str, ModelCapacityState] = field(init=False)

    def __post_init__(self) -> None:
        self.capacities = {
            str(model.name): ModelCapacityState(
                spec=model,
                window_seconds=self.window_seconds,
                clock=self.clock,
                initial_fill=self.initial_fill,
                quota=None if self.runtime is None else self.runtime.ledger_for(model),
            )
            for model in self.models
        }

    async def reserve(self, assignment: ModelAssignment) -> CapacityReservation | None:
        capacity = self.capacities.get(assignment.model_name)
        if capacity is None:
            return None
        return await capacity.reserve(tokens=assignment.total_reserved_tokens)

    async def release(
        self,
        reservation: CapacityReservation,
        *,
        usage: Usage | None = None,
    ) -> None:
        capacity = self.capacities.get(reservation.model_name)
        if capacity is None:
            return
        actual_tokens = (
            reservation.reserved_tokens
            if usage is None
            else usage.input_tokens + usage.output_tokens
        )
        await capacity.release(reservation, actual_tokens=actual_tokens)

    async def cancel(self, reservation: CapacityReservation) -> None:
        capacity = self.capacities.get(reservation.model_name)
        if capacity is None:
            return
        await capacity.cancel(reservation)

    async def snapshot(self) -> Mapping[str, CapacitySnapshot]:
        return {
            model_name: await capacity.snapshot()
            for model_name, capacity in self.capacities.items()
        }


__all__ = [
    "DEFAULT_INITIAL_FILL",
    "CapacityCheck",
    "CapacityReservation",
    "CapacitySnapshot",
    "CapacityState",
    "ModelCapacityState",
]
