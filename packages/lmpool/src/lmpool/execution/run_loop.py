
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from lmpool.contracts import AcceptedUnit
from lmpool.errors import CapacityTimeoutError, ModelUnavailableError
from lmpool.execution.cleanup import finish_cleanup
from lmpool.execution.health import PROBE_RETRY_SECONDS
from lmpool.execution.retry import RetryExhaustedError
from lmpool.execution.tracing_guard import SafeJobTrace
from lmpool.execution.units import Completed, ExecutionError, accepted_unit, completed_unit_id
from lmpool.logging import ContextLoggerAdapter
from lmpool.planning.plan import ExecutionPlan
from lmpool.scheduling.scheduler import ScheduledAssignment, Scheduler

CAPACITY_WAIT_WARNING_SECONDS = 1.0

MIN_CAPACITY_WAIT_SECONDS = 0.05

RunUnit = Callable[
    [ScheduledAssignment, Mapping[str, Completed]],
    Coroutine[Any, Any, Completed],
]
AcceptedObserver = Callable[[AcceptedUnit], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class BackfillLoop:
    scheduler: Scheduler

    async def run(
        self,
        *,
        plan: ExecutionPlan,
        subrequest_limit: int,
        run_unit: RunUnit,
        capacity_timeout_seconds: float,
        trace: SafeJobTrace | None,
        execution_logger: ContextLoggerAdapter,
        on_accepted: AcceptedObserver | None = None,
        initial_completed: Sequence[Completed] = (),
    ) -> list[Completed]:
        completed: dict[str, Completed] = {
            completed_unit_id(item): item for item in initial_completed
        }
        expected_unit_ids = set(plan.all_unit_ids)

        # Keep the cold-start decision local to this run across capacity refills.
        schedule = self.scheduler.schedule
        if (routing := self.scheduler.active_cache_routing) is not None:
            comparison = await asyncio.to_thread(
                routing.compare, plan, completed_unit_ids=tuple(completed)
            )
            schedule = partial(schedule, _cache_comparison=comparison)

        waited_seconds = 0.0
        pending: dict[asyncio.Task[Completed], str] = {}
        try:
            while not expected_unit_ids.issubset(completed):
                available_slots = subrequest_limit - len(pending)
                if available_slots > 0:
                    decision = await schedule(
                        plan,
                        completed_unit_ids=tuple(completed),
                        in_flight_unit_ids=tuple(pending.values()),
                        max_assignments=available_slots,
                    )
                    if decision.assignments:
                        for scheduled in decision.assignments:
                            task = asyncio.create_task(run_unit(scheduled, completed))
                            pending[task] = scheduled.unit_id
                    if trace is not None:
                        await trace.record_schedule_decision(
                            decision,
                            completed_unit_ids=tuple(sorted(completed)),
                        )
                    if decision.assignments:
                        continue
                    if not pending:
                        waited_seconds += await self._wait_for_capacity(
                            decision_wait_seconds=decision.wait_seconds,
                            waited_seconds=waited_seconds,
                            capacity_timeout_seconds=capacity_timeout_seconds,
                            expected_unit_ids=expected_unit_ids,
                            completed=completed,
                            trace=trace,
                            execution_logger=execution_logger,
                        )
                        continue

                done, _ = await asyncio.wait(set(pending), return_when=asyncio.FIRST_COMPLETED)
                accepted = False
                for task in done:
                    pending.pop(task)
                    try:
                        result = task.result()
                    except RetryExhaustedError as exc:
                        if exc.failures and all(
                            isinstance(failure, ModelUnavailableError) for failure in exc.failures
                        ):
                            continue
                        raise
                    if on_accepted is not None:
                        await on_accepted(accepted_unit(result))
                    completed[completed_unit_id(result)] = result
                    accepted = True
                if accepted:
                    waited_seconds = 0.0
                elif not pending:
                    waited_seconds += await self._wait_for_capacity(
                        decision_wait_seconds=PROBE_RETRY_SECONDS,
                        waited_seconds=waited_seconds,
                        capacity_timeout_seconds=capacity_timeout_seconds,
                        expected_unit_ids=expected_unit_ids,
                        completed=completed,
                        trace=trace,
                        execution_logger=execution_logger,
                    )
        except BaseException:
            for task in pending:
                if not task.done():
                    task.cancel()
            await finish_cleanup(asyncio.gather(*pending, return_exceptions=True))
            raise

        return list(completed.values())

    @staticmethod
    async def _wait_for_capacity(
        *,
        decision_wait_seconds: float | None,
        waited_seconds: float,
        capacity_timeout_seconds: float,
        expected_unit_ids: set[str],
        completed: Mapping[str, Completed],
        trace: SafeJobTrace | None,
        execution_logger: ContextLoggerAdapter,
    ) -> float:
        if decision_wait_seconds is None:
            missing = sorted(expected_unit_ids.difference(completed))
            raise ExecutionError(f"Scheduler made no progress; incomplete unit ids: {missing!r}.")

        sleep_seconds = max(decision_wait_seconds, MIN_CAPACITY_WAIT_SECONDS)
        if waited_seconds + sleep_seconds > capacity_timeout_seconds:
            raise CapacityTimeoutError(
                f"Timed out waiting for scheduled capacity after {waited_seconds:.2f} seconds."
            )
        completed_unit_ids: Sequence[str] = tuple(sorted(completed))
        if trace is not None:
            await trace.record_capacity_wait(
                wait_seconds=sleep_seconds,
                completed_unit_ids=completed_unit_ids,
            )
        execution_logger.log(
            logging.WARNING if sleep_seconds >= CAPACITY_WAIT_WARNING_SECONDS else logging.DEBUG,
            "lmpool.capacity.wait",
            extra={"wait_seconds": sleep_seconds, "completed_unit_count": len(completed)},
        )
        await asyncio.sleep(sleep_seconds)
        return sleep_seconds


__all__ = [
    "CAPACITY_WAIT_WARNING_SECONDS",
    "MIN_CAPACITY_WAIT_SECONDS",
    "AcceptedObserver",
    "BackfillLoop",
    "RunUnit",
]
