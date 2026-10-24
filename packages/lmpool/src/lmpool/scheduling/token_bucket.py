
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import uuid4

from lmpool.validation import require_finite_number


@dataclass(frozen=True, slots=True)
class BucketReservation:
    id: str
    amount: int


@dataclass(frozen=True, slots=True)
class BucketSnapshot:
    capacity: int
    available: float
    window_seconds: float
    reserved: int


@dataclass(slots=True)
class TokenBucket:
    capacity: int
    window_seconds: float = 60.0
    clock: Callable[[], float] = time.monotonic
    initial_fill: float = 0.5
    _available: float = field(init=False)
    _updated_at: float = field(init=False)
    _reservations: dict[str, int] = field(init=False, default_factory=dict)
    _lock: asyncio.Lock = field(init=False, default_factory=asyncio.Lock)

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("capacity must be greater than zero")
        require_finite_number(
            self.window_seconds, "window_seconds", error_cls=ValueError, exclusive_minimum=0
        )
        if not 0.0 <= self.initial_fill <= 1.0:
            raise ValueError("initial_fill must be between 0.0 and 1.0")
        self._available = float(self.capacity) * self.initial_fill
        self._updated_at = self.clock()

    async def reserve(self, amount: int) -> BucketReservation | None:
        self._validate_amount(amount)
        async with self._lock:
            self._refill()
            if amount > self.capacity or amount > self._available:
                return None
            self._available -= amount
            reservation = BucketReservation(id=uuid4().hex, amount=amount)
            self._reservations[reservation.id] = reservation.amount
            return reservation

    async def release(self, reservation: BucketReservation) -> None:
        async with self._lock:
            self._refill()
            amount = self._reservations.pop(reservation.id, 0)
            self._available = min(float(self.capacity), self._available + amount)

    async def reconcile(
        self,
        reservation: BucketReservation,
        *,
        actual_amount: int,
    ) -> None:
        self._validate_amount(actual_amount)
        async with self._lock:
            self._refill()
            reserved_amount = self._reservations.pop(
                reservation.id,
                reservation.amount,
            )
            delta = reserved_amount - actual_amount
            self._available = min(float(self.capacity), self._available + delta)

    async def earliest_wait(self, amount: int) -> float | None:
        self._validate_amount(amount)
        async with self._lock:
            self._refill()
            if amount > self.capacity:
                return None
            if amount <= self._available:
                return 0.0
            missing = amount - self._available
            return missing / self._refill_rate

    async def snapshot(self) -> BucketSnapshot:
        async with self._lock:
            self._refill()
            return BucketSnapshot(
                capacity=self.capacity,
                available=self._available,
                window_seconds=self.window_seconds,
                reserved=sum(self._reservations.values()),
            )

    @property
    def _refill_rate(self) -> float:
        return float(self.capacity) / self.window_seconds

    def _refill(self) -> None:
        now = self.clock()
        elapsed = max(0.0, now - self._updated_at)
        if elapsed:
            self._available = min(
                float(self.capacity),
                self._available + elapsed * self._refill_rate,
            )
            self._updated_at = now

    @staticmethod
    def _validate_amount(amount: int) -> None:
        if amount < 0:
            raise ValueError("amount must be non-negative")


__all__ = ["BucketReservation", "BucketSnapshot", "TokenBucket"]
