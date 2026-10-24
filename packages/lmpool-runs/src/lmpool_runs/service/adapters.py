
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from lmpool.contracts import AcceptedUnit
from lmpool.response import CompletionResponse

from lmpool_runs._shared import RunIntegrityError, _failure_detail
from lmpool_runs.views import PartView, RunStatus, RunView, WorkStatus, WorkUnitView

if TYPE_CHECKING:
    from lmpool.planning.explanation import CostForecast
    from lmpool.planning.plan import ExecutionPlan
    from lmpool.pool import OnlinePool
    from lmpool.request import CompletionRequest
    from lmpool_batch.models import BatchJobSnapshot
    from lmpool_batch.pool import BatchPool

    from lmpool_runs.compilers import CompiledJob
    from lmpool_runs.declarative import DeclarativeJobSpec
    from lmpool_runs.observer import _DurableExecutionObserver
    from lmpool_runs.service.store import RunStore

__all__ = [
    "AdvanceCompleted",
    "AdvanceDeferred",
    "AdvanceFailed",
    "AdvanceResult",
    "BatchAxisOperations",
    "BatchExecutionStore",
    "CancellationWatch",
    "CheckpointSink",
    "ContextFactory",
    "ExecutionAdapter",
    "ExecutionContext",
    "ExecutionError",
    "FinalizeRun",
    "NodePoolResolver",
    "PartFailureSettler",
    "PoolResolver",
    "RestoredRunSource",
    "RunEngine",
    "RunExecutionStore",
]


@dataclass(frozen=True, slots=True)
class ExecutionError:
    code: str
    message: str
    stage: str
    retryable: bool = False
    status_code: int | None = None
    provider_code: str | None = None
    retry_after_seconds: float | None = None

    @classmethod
    def capture(
        cls, error: BaseException, *, stage: str, retryable: bool = False
    ) -> ExecutionError:
        status_code, provider_code, retry_after_seconds = _failure_detail(error)
        return cls(
            code=type(error).__name__,
            message=str(error),
            stage=stage,
            retryable=retryable,
            status_code=status_code,
            provider_code=provider_code,
            retry_after_seconds=retry_after_seconds,
        )


@dataclass(frozen=True, slots=True)
class AdvanceCompleted:
    response: CompletionResponse


@dataclass(frozen=True, slots=True)
class AdvanceDeferred:
    wakeup_in_seconds: float


@dataclass(frozen=True, slots=True)
class AdvanceFailed:
    error: ExecutionError


AdvanceResult = AdvanceCompleted | AdvanceDeferred | AdvanceFailed


@runtime_checkable
class CancellationWatch(Protocol):
    async def requested(self) -> bool: ...


@runtime_checkable
class CheckpointSink(Protocol):
    async def record_accepted(self, unit: AcceptedUnit) -> None: ...


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    run_id: str
    generation: int
    revision: int
    worker_id: str
    cancellation: CancellationWatch
    checkpoints: CheckpointSink


@runtime_checkable
class ExecutionAdapter(Protocol):
    async def advance_part(self, context: ExecutionContext, part_id: str) -> AdvanceResult: ...

    async def cancel_parts(self, context: ExecutionContext) -> bool: ...


class RepositoryCancellationWatch:
    __slots__ = ("_run_id", "_store")

    def __init__(self, store: RunStore, run_id: str) -> None:
        self._store = store
        self._run_id = run_id

    async def requested(self) -> bool:
        view = await self._store.status(self._run_id)
        return view.status is RunStatus.CANCEL_REQUESTED


class RepositoryCheckpointSink:
    __slots__ = ("_generation", "_identity_lock", "_run_id", "_semantic_identity", "_store")

    def __init__(self, store: RunStore, run_id: str, generation: int) -> None:
        self._store = store
        self._run_id = run_id
        self._generation = generation
        self._semantic_identity: str | None = None
        self._identity_lock = asyncio.Lock()

    async def record_accepted(self, unit: AcceptedUnit) -> None:
        async with self._identity_lock:
            if self._semantic_identity is None:
                self._semantic_identity = await self._store.submission_semantic_fingerprint(
                    self._run_id
                )
            fingerprint = self._semantic_identity
        if unit.semantic_identity is None:
            unit = replace(unit, semantic_identity=fingerprint)
        elif unit.semantic_identity != fingerprint:
            raise RunIntegrityError(
                f"checkpoint semantic identity for run {self._run_id} does not match "
                "the accepted workload"
            )
        await self._store.record_accepted_unit(
            self._run_id, unit, expected_generation=self._generation
        )


ContextFactory = Callable[[str, int, str], Awaitable[ExecutionContext]]
"""Builds the execution context for one claimed run (run_id, generation, worker)."""

FinalizeRun = Callable[[str, int], Awaitable[None]]
"""Applies the durable terminal-state policy for a settled run (run_id, generation)."""

PartFailureSettler = Callable[
    [str, str, int, BaseException, "OnlinePool | BatchPool | None"], Awaitable[bool]
]
"""Turns a raised part failure into durable state; True once terminally failed."""


@runtime_checkable
class RunExecutionStore(Protocol):
    async def status(self, run_id: str) -> RunView: ...

    async def parts(self, run_id: str) -> Sequence[PartView]: ...

    async def transition_run(
        self,
        run_id: str,
        status: RunStatus,
        *,
        expected_generation: int | None = None,
    ) -> None: ...

    async def transition_part(
        self,
        run_id: str,
        part_id: str,
        status: WorkStatus,
        *,
        output: str | None = None,
        failure_code: str | None = None,
        cost: Decimal | None = None,
        expected_generation: int | None = None,
    ) -> None: ...

    async def record_failure(
        self,
        run_id: str,
        *,
        code: str,
        stage: str,
        message: str,
        retryable: bool,
        expected_generation: int | None = None,
    ) -> None: ...

    async def defer(
        self,
        run_id: str,
        delay_seconds: float,
        *,
        expected_generation: int | None = None,
    ) -> None: ...

    async def record_plan_cost(
        self,
        run_id: str,
        plan: ExecutionPlan,
        *,
        forecast: CostForecast | None = None,
        expected_generation: int | None = None,
    ) -> None: ...

    async def record_graph_plan_cost(
        self,
        run_id: str,
        unit_id: str,
        plan: ExecutionPlan,
        *,
        forecast: CostForecast | None,
        expected_generation: int,
    ) -> bool: ...

    async def store_plan(
        self,
        run_id: str,
        plan: ExecutionPlan,
        *,
        expected_generation: int | None = None,
    ) -> None: ...

    async def work_units(self, run_id: str) -> tuple[WorkUnitView, ...]: ...

    def durable_observer(
        self,
        run_id: str,
        *,
        generation: int,
        part_id: str | None = None,
        unit_id: str | None = None,
    ) -> _DurableExecutionObserver: ...


class BatchAxisOperations(Protocol):
    async def advance_batch_part(
        self,
        run_id: str,
        part_id: str,
        generation: int,
        pool: BatchPool,
        request: CompletionRequest,
        compiled: CompiledJob,
        worker_id: str,
    ) -> AdvanceCompleted | AdvanceDeferred: ...

    async def part_has_live_provider_batch(
        self, run_id: str, part_id: str, generation: int
    ) -> bool: ...

    async def cancel_provider_batches(
        self, run_id: str, generation: int, worker_id: str
    ) -> bool: ...

    async def settle_provider_batch(
        self,
        run_id: str,
        part_id: str,
        *,
        generation: int,
        worker_id: str,
        pool: BatchPool,
        compiled: CompiledJob,
        stored_snapshot: BatchJobSnapshot,
    ) -> bool: ...


@runtime_checkable
class BatchExecutionStore(Protocol):
    async def parts(self, run_id: str) -> Sequence[PartView]: ...

    async def active_pool_path(self, run_id: str) -> Path | None: ...

    async def batch_snapshot(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> str | None: ...

    async def save_batch_snapshot(
        self,
        run_id: str,
        part_id: str,
        snapshot_json: str,
        *,
        expected_generation: int | None = None,
        lease_owner: str | None = None,
    ) -> None: ...

    async def reconcile_batch_attempts(
        self,
        run_id: str,
        part_id: str,
        snapshot: BatchJobSnapshot,
        *,
        expected_generation: int | None = None,
    ) -> None: ...

    async def reset_transient_poll_failures(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> None: ...

    async def record_transient_poll_failure(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> int: ...

    async def defer(
        self,
        run_id: str,
        delay_seconds: float,
        *,
        expected_generation: int | None = None,
    ) -> None: ...


PoolResolver = Callable[[str, "Path | None"], Awaitable["OnlinePool | BatchPool"]]
"""Resolves the pool one run executes on (run_id, active pool path)."""

NodePoolResolver = Callable[[str, str, "DeclarativeJobSpec"], Awaitable["OnlinePool | BatchPool"]]
"""Resolves the pool one graph node executes on (run_id, node_id, node spec)."""

RestoredRunSource = Callable[[str], Awaitable["tuple[DeclarativeJobSpec, CompiledJob]"]]
"""Restores the typed spec and compiled workload a run was submitted with."""


@runtime_checkable
class RunEngine(Protocol):
    async def execute_restored(
        self,
        run_id: str,
        generation: int,
        spec: DeclarativeJobSpec,
        compiled: CompiledJob,
        worker_id: str,
    ) -> None: ...

    async def cancel_provider_work(self, run_id: str, generation: int, worker_id: str) -> bool: ...
