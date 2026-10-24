
from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from lmpool.errors import ConfigurationError

from lmpool_runs._shared import logger
from lmpool_runs.service.adapters import (
    AdvanceDeferred,
    AdvanceResult,
    ExecutionAdapter,
    ExecutionContext,
)
from lmpool_runs.stopping import AcceptedResultTarget
from lmpool_runs.views import RunStatus, WorkStatus


class PartState(Protocol):
    part_id: str
    status: WorkStatus


@runtime_checkable
class AcceptanceStore(Protocol):
    async def exclude_pending(
        self,
        run_id: str,
        target: AcceptedResultTarget,
        *,
        expected_generation: int,
        lease_owner: str,
    ) -> bool: ...


@runtime_checkable
class DependencyStore(Protocol):
    async def parts(self, run_id: str) -> Sequence[PartState]: ...

    async def transition_part(
        self,
        run_id: str,
        part_id: str,
        status: WorkStatus,
        *,
        failure_code: str | None = None,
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

    async def transition_run(
        self,
        run_id: str,
        status: RunStatus,
        *,
        expected_generation: int | None = None,
    ) -> None: ...

    async def defer(
        self,
        run_id: str,
        delay_seconds: float,
        *,
        expected_generation: int | None = None,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class DependencyScheduling:
    dependencies: Mapping[str, tuple[str, ...]]
    minimums: Mapping[str, int]
    continue_independent_work: bool
    max_parallel: int | None
    generation: int
    acceptance_target: AcceptedResultTarget | None = None


class DependencyCoordinator:
    def __init__(self, store: DependencyStore) -> None:
        self._store = store

    async def run(
        self,
        run_id: str,
        *,
        scheduling: DependencyScheduling,
        adapter: ExecutionAdapter,
        context: ExecutionContext,
    ) -> bool:
        if scheduling.acceptance_target is not None and not isinstance(
            self._store, AcceptanceStore
        ):
            raise ConfigurationError("accepted targets require an atomic exclusion store")
        runnable = {WorkStatus.PENDING, WorkStatus.READY, WorkStatus.RUNNING}
        pending = {
            part.part_id for part in await self._store.parts(run_id) if part.status in runnable
        }
        generation = scheduling.generation
        while pending:
            states = {part.part_id: part for part in await self._store.parts(run_id)}
            pending = {part_id for part_id in pending if states[part_id].status in runnable}
            target = scheduling.acceptance_target
            remaining = _remaining_target(states, target)
            if remaining is not None and remaining <= 0:
                await self._exclude_at_target(run_id, scheduling, context)
                return True
            readiness = {
                part_id: _dependency_readiness(part_id, states, scheduling) for part_id in pending
            }
            blocked = {part_id for part_id, status in readiness.items() if status == "blocked"}
            for part_id in blocked:
                await self._store.transition_part(
                    run_id,
                    part_id,
                    WorkStatus.BLOCKED,
                    failure_code="dependency_threshold_not_met",
                    expected_generation=generation,
                )
            pending.difference_update(blocked)
            ready = _ready_wave(
                [part_id for part_id in pending if readiness[part_id] == "ready"],
                scheduling,
                remaining,
            )
            if not ready:
                if pending:
                    await self._reconcile_unresolved(run_id, pending, states, scheduling)
                break
            settled, wakeups = await _advance_wave(adapter, context, ready)
            pending.difference_update(
                part_id for part_id, done in zip(ready, settled, strict=True) if done
            )
            if await self._stop_after_failure(run_id, ready, pending, scheduling, adapter, context):
                return True
            if wakeups:
                await self._store.transition_run(
                    run_id, RunStatus.WAITING, expected_generation=generation
                )
                await self._store.defer(run_id, min(wakeups), expected_generation=generation)
                return False
            if await context.cancellation.requested():
                await self._cancel_pending(run_id, pending, generation)
                return True
        return True

    async def _exclude_at_target(
        self, run_id: str, scheduling: DependencyScheduling, context: ExecutionContext
    ) -> None:
        target = scheduling.acceptance_target
        if target is None or not isinstance(self._store, AcceptanceStore):
            raise ConfigurationError("accepted targets require an atomic exclusion store")
        stopped = await self._store.exclude_pending(
            run_id,
            target,
            expected_generation=scheduling.generation,
            lease_owner=context.worker_id,
        )
        if not stopped:
            raise ConfigurationError("accepted target was not confirmed by the atomic store")

    async def _reconcile_unresolved(
        self,
        run_id: str,
        pending: set[str],
        states: Mapping[str, PartState],
        scheduling: DependencyScheduling,
    ) -> None:
        diagnostics = {
            part_id: {
                dependency: states[dependency].status.value
                for dependency in scheduling.dependencies.get(part_id, ())
            }
            for part_id in sorted(pending)
        }
        logger.error(
            "lmpool.dependency.unresolved",
            extra={
                "run_id": run_id,
                "generation": scheduling.generation,
                "parts": sorted(pending),
                "dependency_states": diagnostics,
            },
        )
        await self._store.record_failure(
            run_id,
            code="DependencyGraphUnresolved",
            stage="lifecycle",
            message=(
                "Dependency lifecycle could not resolve parts "
                f"{sorted(pending)!r}; dependency states: {diagnostics!r}"
            ),
            retryable=False,
            expected_generation=scheduling.generation,
        )
        for part_id in sorted(pending):
            await self._store.transition_part(
                run_id,
                part_id,
                WorkStatus.BLOCKED,
                failure_code="dependency_graph_unresolved",
                expected_generation=scheduling.generation,
            )

    async def _cancel_pending(self, run_id: str, pending: Iterable[str], generation: int) -> None:
        for part_id in pending:
            await self._store.transition_part(
                run_id, part_id, WorkStatus.CANCELLED, expected_generation=generation
            )

    async def _stop_after_failure(
        self,
        run_id: str,
        ready: Sequence[str],
        pending: set[str],
        scheduling: DependencyScheduling,
        adapter: ExecutionAdapter,
        context: ExecutionContext,
    ) -> bool:
        if scheduling.continue_independent_work:
            return False
        states = {part.part_id: part for part in await self._store.parts(run_id)}
        if not any(states[part_id].status is WorkStatus.FAILED for part_id in ready):
            return False
        await adapter.cancel_parts(context)
        await self._cancel_pending(run_id, pending, scheduling.generation)
        await self._stop_independent_work(run_id, pending, scheduling.generation)
        return True

    async def _stop_independent_work(
        self, run_id: str, part_ids: Iterable[str], generation: int
    ) -> None:
        for part_id in tuple(part_ids):
            await self._store.transition_part(
                run_id,
                part_id,
                WorkStatus.BLOCKED,
                failure_code="independent_work_stopped",
                expected_generation=generation,
            )


def _remaining_target(
    states: Mapping[str, PartState], target: AcceptedResultTarget | None
) -> int | None:
    if target is None:
        return None
    accepted = sum(states[part_id].status is WorkStatus.SUCCEEDED for part_id in target.part_ids)
    return target.count - accepted


def _dependency_readiness(
    part_id: str, states: Mapping[str, PartState], scheduling: DependencyScheduling
) -> Literal["ready", "blocked", "waiting"]:
    needs = scheduling.dependencies.get(part_id, ())
    if not needs:
        return "ready"
    statuses = [states[dependency].status for dependency in needs]
    failed = {WorkStatus.FAILED, WorkStatus.BLOCKED, WorkStatus.CANCELLED}
    terminal = {WorkStatus.SUCCEEDED, *failed}
    doomed = sum(status in failed for status in statuses)
    threshold = scheduling.minimums.get(part_id, len(needs))
    if len(needs) - doomed < threshold:
        return "blocked"
    if all(status in terminal for status in statuses):
        accepted = sum(status is WorkStatus.SUCCEEDED for status in statuses)
        return "ready" if accepted >= threshold else "blocked"
    return "waiting"


def _ready_wave(
    ready: Sequence[str], scheduling: DependencyScheduling, remaining: int | None
) -> list[str]:
    ordered = sorted(ready)
    target = scheduling.acceptance_target
    if target is not None:
        ranks = {part_id: index for index, part_id in enumerate(target.part_ids)}
        ordered.sort(key=lambda part_id: (ranks.get(part_id, -1), part_id))
    limit = 1 if not scheduling.continue_independent_work else scheduling.max_parallel
    if remaining is not None:
        limit = remaining if limit is None else min(limit, remaining)
    return ordered if limit is None else ordered[:limit]


async def _advance_wave(
    adapter: ExecutionAdapter, context: ExecutionContext, ready: Sequence[str]
) -> tuple[list[bool], list[float]]:
    tasks = [asyncio.create_task(adapter.advance_part(context, part_id)) for part_id in ready]
    try:
        results: tuple[AdvanceResult, ...] = tuple(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        settlement = asyncio.gather(*tasks, return_exceptions=True)
        while not settlement.done():
            try:
                await asyncio.shield(settlement)
            except asyncio.CancelledError:
                continue
        raise
    settled: list[bool] = []
    wakeups: list[float] = []
    for result in results:
        if isinstance(result, AdvanceDeferred):
            settled.append(False)
            wakeups.append(result.wakeup_in_seconds)
        else:
            settled.append(True)
    return settled, wakeups


__all__ = [
    "DependencyCoordinator",
    "DependencyScheduling",
    "DependencyStore",
    "PartState",
]
