
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from lmpool.errors import ConflictingQuotaError
from lmpool.scheduling.token_bucket import BucketReservation, TokenBucket
from lmpool.validation import require_finite_number

if TYPE_CHECKING:
    from lmpool.model import ModelLimits, ModelSpec

DEFAULT_INITIAL_FILL = 0.5


@dataclass(frozen=True, slots=True)
class QuotaKey:
    provider: str
    deployment: str
    account: str | None = None

    @classmethod
    def for_model(cls, spec: ModelSpec) -> QuotaKey:
        group = getattr(spec, "quota_group", None)
        account = None if spec.connection is None else spec.connection.quota_identity
        if group is not None:
            return cls(provider=str(spec.provider), deployment=f"group:{group}", account=account)
        return cls(provider=str(spec.provider), deployment=str(spec.model), account=account)


@dataclass(frozen=True, slots=True)
class LedgerCheck:
    slot_available: bool
    token_wait: float | None
    request_wait: float | None


@dataclass(frozen=True, slots=True)
class LedgerReservation:
    token: BucketReservation | None
    request: BucketReservation | None
    tokens: int


@dataclass(frozen=True, slots=True)
class LedgerSnapshot:
    active_requests: int
    max_parallel_requests: int
    token_capacity: int | None
    token_available: float | None
    request_capacity: int | None
    request_available: float | None


class QuotaLedger:
    def __init__(
        self,
        key: QuotaKey,
        limits: ModelLimits,
        *,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        initial_fill: float = DEFAULT_INITIAL_FILL,
    ) -> None:
        self.key = key
        self.max_parallel_requests = int(limits.max_parallel_requests)
        self.window_seconds = window_seconds
        self.clock = clock
        self.initial_fill = initial_fill
        tokens_per_minute = getattr(limits, "tokens_per_minute", None)
        requests_per_minute = getattr(limits, "requests_per_minute", None)
        self._active_requests = 0
        self._token_bucket = (
            None
            if tokens_per_minute is None
            else TokenBucket(
                capacity=int(tokens_per_minute),
                window_seconds=window_seconds,
                clock=clock,
                initial_fill=initial_fill,
            )
        )
        self._request_bucket = (
            None
            if requests_per_minute is None
            else TokenBucket(
                capacity=int(requests_per_minute),
                window_seconds=window_seconds,
                clock=clock,
                initial_fill=initial_fill,
            )
        )

    def assert_compatible(self, limits: ModelLimits) -> None:
        conflicts: list[str] = []
        if int(limits.max_parallel_requests) != self.max_parallel_requests:
            conflicts.append(
                f"max_parallel_requests {int(limits.max_parallel_requests)} != "
                f"{self.max_parallel_requests}"
            )
        for name, bucket in (
            ("tokens_per_minute", self._token_bucket),
            ("requests_per_minute", self._request_bucket),
        ):
            declared = getattr(limits, name, None)
            existing = None if bucket is None else bucket.capacity
            if declared != existing:
                conflicts.append(f"{name} {declared} != {existing}")
        if conflicts:
            raise ConflictingQuotaError(
                f"Quota {self.key} is already defined with a conflicting "
                f"configuration: {'; '.join(conflicts)}. Deployments sharing one "
                "quota must declare identical limits, or use an explicit "
                "quota_group per configuration."
            )

    async def check(self, *, tokens: int, requests: int = 1) -> LedgerCheck:
        if tokens < 0 or requests < 0:
            raise ValueError("tokens and requests must be non-negative")
        slot_available = self._active_requests < self.max_parallel_requests
        token_wait = await self._bucket_wait(self._token_bucket, tokens)
        request_wait = await self._bucket_wait(self._request_bucket, requests)
        return LedgerCheck(
            slot_available=slot_available,
            token_wait=token_wait,
            request_wait=request_wait,
        )

    async def reserve(self, *, tokens: int, requests: int = 1) -> LedgerReservation | None:
        if tokens < 0 or requests < 0:
            raise ValueError("tokens and requests must be non-negative")
        if self._active_requests >= self.max_parallel_requests:
            return None
        self._active_requests += 1

        token_reservation: BucketReservation | None = None
        rolled_back = False

        async def _rollback() -> None:
            nonlocal rolled_back
            if rolled_back:
                return
            rolled_back = True
            self._active_requests = max(0, self._active_requests - 1)
            if token_reservation is not None and self._token_bucket is not None:
                await self._token_bucket.release(token_reservation)

        try:
            token_reservation = await self._reserve_bucket(self._token_bucket, tokens)
            if self._token_bucket is not None and token_reservation is None:
                await _rollback()
                return None
            request_reservation = await self._reserve_bucket(self._request_bucket, requests)
            if self._request_bucket is not None and request_reservation is None:
                await _rollback()
                return None
        except BaseException:
            await _rollback()
            raise

        return LedgerReservation(
            token=token_reservation,
            request=request_reservation,
            tokens=tokens,
        )

    async def release(
        self,
        reservation: LedgerReservation,
        *,
        actual_tokens: int | None = None,
        release_request_token: bool = False,
    ) -> None:
        self._active_requests = max(0, self._active_requests - 1)
        if reservation.token is not None and self._token_bucket is not None:
            if actual_tokens is None:
                await self._token_bucket.release(reservation.token)
            else:
                await self._token_bucket.reconcile(
                    reservation.token,
                    actual_amount=actual_tokens,
                )
        if (
            release_request_token
            and reservation.request is not None
            and self._request_bucket is not None
        ):
            await self._request_bucket.release(reservation.request)

    async def active_requests(self) -> int:
        return self._active_requests

    async def snapshot(self) -> LedgerSnapshot:
        token_snapshot = (
            await self._token_bucket.snapshot() if self._token_bucket is not None else None
        )
        request_snapshot = (
            await self._request_bucket.snapshot() if self._request_bucket is not None else None
        )
        return LedgerSnapshot(
            active_requests=self._active_requests,
            max_parallel_requests=self.max_parallel_requests,
            token_capacity=token_snapshot.capacity if token_snapshot is not None else None,
            token_available=token_snapshot.available if token_snapshot is not None else None,
            request_capacity=(request_snapshot.capacity if request_snapshot is not None else None),
            request_available=(
                request_snapshot.available if request_snapshot is not None else None
            ),
        )

    @staticmethod
    async def _bucket_wait(bucket: TokenBucket | None, amount: int) -> float | None:
        if bucket is None:
            return 0.0
        return await bucket.earliest_wait(amount)

    @staticmethod
    async def _reserve_bucket(
        bucket: TokenBucket | None,
        amount: int,
    ) -> BucketReservation | None:
        if bucket is None:
            return None
        return await bucket.reserve(amount)


class PoolRuntime:
    def __init__(
        self,
        *,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        initial_fill: float = DEFAULT_INITIAL_FILL,
    ) -> None:
        require_finite_number(
            window_seconds, "window_seconds", error_cls=ValueError, exclusive_minimum=0
        )
        require_finite_number(initial_fill, "initial_fill", error_cls=ValueError, minimum=0)
        if initial_fill > 1.0:
            raise ValueError("initial_fill must be between 0.0 and 1.0")
        self.window_seconds = window_seconds
        self.clock = clock
        self.initial_fill = initial_fill
        self._ledgers: dict[QuotaKey, QuotaLedger] = {}
        self._lock = threading.Lock()
        self._closed = False

    def ledger_for(self, spec: ModelSpec) -> QuotaLedger:
        if self._closed:
            raise ConflictingQuotaError(
                "PoolRuntime is closed; it cannot accept new pool compositions"
            )
        key = QuotaKey.for_model(spec)
        with self._lock:
            ledger = self._ledgers.get(key)
            if ledger is None:
                ledger = QuotaLedger(
                    key,
                    spec.limits,
                    window_seconds=self.window_seconds,
                    clock=self.clock,
                    initial_fill=self.initial_fill,
                )
                self._ledgers[key] = ledger
                return ledger
        ledger.assert_compatible(spec.limits)
        return ledger

    def ledgers(self) -> tuple[QuotaLedger, ...]:
        with self._lock:
            return tuple(self._ledgers.values())

    async def aclose(self) -> None:
        self._closed = True

    @property
    def closed(self) -> bool:
        return self._closed

    async def __aenter__(self) -> PoolRuntime:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


__all__ = [
    "DEFAULT_INITIAL_FILL",
    "LedgerCheck",
    "LedgerReservation",
    "LedgerSnapshot",
    "PoolRuntime",
    "QuotaKey",
    "QuotaLedger",
]
