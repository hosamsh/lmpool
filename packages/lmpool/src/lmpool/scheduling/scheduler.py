from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from lmpool.cache_routing import CacheComparison, CacheRouting
from lmpool.errors import CapacityTimeoutError, CostPolicyError, SchedulingError
from lmpool.execution.health import PROBE_RETRY_SECONDS, HealthRegistry
from lmpool.logging import get_logger
from lmpool.planning.plan import ExecutionPlan, ModelAssignment, ReduceUnit, WorkUnit
from lmpool.scheduling.capacity import (
    CapacityReservation,
    CapacitySnapshot,
    CapacityState,
    ModelCapacityState,
)
from lmpool.scheduling.policy import score_assignment

if TYPE_CHECKING:
    from lmpool.model import ModelSpec, PoolPolicy


SchedulableUnit = WorkUnit | ReduceUnit

logger = get_logger("scheduling")


@dataclass(frozen=True, slots=True)
class ScheduledAssignment:
    unit_id: str
    model_name: str
    work_unit: SchedulableUnit
    model_spec: ModelSpec
    assignment: ModelAssignment
    reservation: CapacityReservation

    @property
    def unit(self) -> SchedulableUnit:
        return self.work_unit


@dataclass(frozen=True, slots=True)
class ScheduleDecision:
    assignments: tuple[ScheduledAssignment, ...] = field(default_factory=tuple)
    wait_seconds: float | None = None
    waiting_unit_ids: tuple[str, ...] = field(default_factory=tuple)

    def __iter__(self) -> Iterator[ScheduledAssignment]:
        return iter(self.assignments)

    def __len__(self) -> int:
        return len(self.assignments)


@dataclass(kw_only=True, slots=True)
class Scheduler:
    health: HealthRegistry
    capacities: Mapping[str, ModelCapacityState] | None = None
    policy: PoolPolicy | None = None
    models: Sequence[ModelSpec] = ()
    capacity_state: CapacityState | None = None
    window_seconds: float = 60.0
    cache_routing: CacheRouting | None = None

    def __post_init__(self) -> None:
        if self.capacity_state is not None:
            self.capacities = self.capacity_state.capacities
        elif self.capacities is None:
            self.capacities = {
                str(model.name): ModelCapacityState(
                    spec=model,
                    window_seconds=self.window_seconds,
                )
                for model in self.models
            }
        if not self.capacities:
            raise SchedulingError("scheduler requires at least one model capacity")

    @property
    def _capacity_map(self) -> Mapping[str, ModelCapacityState]:
        if self.capacities is None:
            raise SchedulingError("scheduler capacity map is unavailable")
        return self.capacities

    @property
    def active_cache_routing(self) -> CacheRouting | None:
        if self.policy is None or self.policy.objective != "cheapest":
            return None
        if self.policy.max_estimated_cost is not None and self.policy.cost_bound == "optimistic":
            return None
        return self.cache_routing

    async def schedule(
        self,
        plan: ExecutionPlan,
        *,
        completed_unit_ids: Sequence[str] = (),
        in_flight_unit_ids: Sequence[str] = (),
        max_assignments: int | None = None,
        _cache_comparison: CacheComparison | None = None,
    ) -> ScheduleDecision:
        limit = self._assignment_limit(max_assignments)
        completed = set(completed_unit_ids)
        unavailable = set(in_flight_unit_ids) | completed
        scheduled: list[ScheduledAssignment] = []
        waiting_unit_ids: set[str] = set()
        best_wait: float | None = None

        probing_models: set[str] = set()
        preferred: Mapping[str, str] = {}
        if (routing := self.active_cache_routing) is not None:
            comparison = _cache_comparison or routing.compare(plan, completed_unit_ids=unavailable)
            preferred = comparison.preferred_models

        while len(scheduled) < limit:
            ready_units = self._ready_units(plan, completed=completed, unavailable=unavailable)
            if not ready_units:
                break

            options: list[tuple[float, SchedulableUnit, ModelAssignment]] = []
            future_waits: list[tuple[float, str]] = []
            impossible: list[str] = []
            snapshots: dict[str, CapacitySnapshot] = {}

            for unit in ready_units:
                unit_options, unit_waits, unit_impossible = await self._options_for_unit(
                    unit=unit,
                    plan=plan,
                    probing_models=probing_models,
                    snapshots=snapshots,
                )
                # Only prefer an already eligible, healthy and available deployment.
                target = preferred.get(unit.id)
                if target is not None:
                    unit_options = [
                        o for o in unit_options if o[2].model_name == target
                    ] or unit_options
                options.extend(unit_options)
                future_waits.extend(unit_waits)
                if unit_impossible:
                    impossible.append(unit.id)

            if not options:
                if future_waits:
                    best_wait, waiting_unit_ids = self._merge_waits(
                        current_wait=best_wait,
                        current_units=waiting_unit_ids,
                        waits=future_waits,
                    )
                    break
                if impossible:
                    raise SchedulingError(
                        "ready work cannot fit any model constraints: "
                        f"unit_ids={tuple(impossible)!r}"
                    )
                break

            options.sort(key=lambda item: item[0], reverse=True)
            _, unit, assignment = options[0]
            if self.health.status(assignment.model_name).half_open:
                probing_models.add(assignment.model_name)
            capacity = self._capacity_map[assignment.model_name]
            reservation = await capacity.reserve(tokens=assignment.total_reserved_tokens)
            if reservation is None:
                waiting_unit_ids.add(unit.id)
                check = await capacity.check(tokens=assignment.total_reserved_tokens)
                if check.wait_seconds is not None:
                    best_wait = _min_wait(best_wait, check.wait_seconds)
                unavailable.add(unit.id)
                continue

            scheduled.append(
                ScheduledAssignment(
                    unit_id=unit.id,
                    model_name=assignment.model_name,
                    work_unit=unit,
                    model_spec=capacity.spec,
                    assignment=assignment,
                    reservation=reservation,
                )
            )
            unavailable.add(unit.id)

        decision = ScheduleDecision(
            assignments=tuple(scheduled),
            wait_seconds=best_wait,
            waiting_unit_ids=tuple(sorted(waiting_unit_ids)),
        )
        logger.debug(
            "lmpool.schedule.decision",
            extra={
                "scheduled_count": len(decision.assignments),
                "scheduled_unit_ids": tuple(item.unit_id for item in decision.assignments),
                "wait_seconds": decision.wait_seconds,
                "waiting_unit_ids": decision.waiting_unit_ids,
            },
        )
        return decision

    async def release(
        self,
        scheduled_assignment: ScheduledAssignment,
        *,
        actual_tokens: int | None = None,
        release_request_token: bool = False,
    ) -> None:
        capacity = self._capacity_map.get(scheduled_assignment.model_name)
        if capacity is None:
            raise SchedulingError(f"unknown model capacity: {scheduled_assignment.model_name!r}")
        await capacity.release(
            scheduled_assignment.reservation,
            actual_tokens=actual_tokens,
            release_request_token=release_request_token,
        )

    async def cancel(self, scheduled_assignment: ScheduledAssignment) -> None:
        capacity = self._capacity_map.get(scheduled_assignment.model_name)
        if capacity is None:
            raise SchedulingError(f"unknown model capacity: {scheduled_assignment.model_name!r}")
        await capacity.cancel(scheduled_assignment.reservation)

    async def _options_for_unit(
        self,
        *,
        unit: SchedulableUnit,
        plan: ExecutionPlan,
        probing_models: frozenset[str] | set[str] = frozenset(),
        snapshots: dict[str, CapacitySnapshot] | None = None,
    ) -> tuple[
        list[tuple[float, SchedulableUnit, ModelAssignment]],
        list[tuple[float, str]],
        bool,
    ]:
        options: list[tuple[float, SchedulableUnit, ModelAssignment]] = []
        waits: list[tuple[float, str]] = []
        saw_assignment = False
        saw_eventual = False
        cost_rejected: str | None = None

        for assignment in plan.assignments_for(unit.id):
            saw_assignment = True
            capacity = self._capacity_map.get(assignment.model_name)
            if capacity is None:
                continue
            health = self.health.status(assignment.model_name)
            if not health.available:
                if health.ejected:
                    continue
                saw_eventual = True
                retry_after = health.retry_after_seconds
                if retry_after is not None:
                    waits.append((retry_after, unit.id))
                continue
            if health.half_open and assignment.model_name in probing_models:
                saw_eventual = True
                waits.append((PROBE_RETRY_SECONDS, unit.id))
                continue
            if self._violates_cost_policy(assignment):
                cost_rejected = assignment.model_name
                continue
            if not self._fits_static_limits(assignment, capacity):
                continue

            check = await capacity.check(tokens=assignment.total_reserved_tokens)
            if check.available_now:
                snapshot = snapshots.get(assignment.model_name) if snapshots is not None else None
                if snapshot is None:
                    snapshot = await capacity.snapshot()
                    if snapshots is not None:
                        snapshots[assignment.model_name] = snapshot
                score = score_assignment(
                    policy=self.policy,
                    assignment=assignment,
                    capacity=snapshot,
                    health=health,
                    model_quality=float(capacity.spec.quality),
                )
                options.append((score.score, unit, assignment))
            elif check.can_eventually_fit:
                saw_eventual = True
                if check.wait_seconds is not None:
                    waits.append((check.wait_seconds, unit.id))

        if not options and not saw_eventual and not waits and cost_rejected is not None:
            raise CostPolicyError(
                "assignment estimated cost exceeds policy: "
                f"unit_id={unit.id!r}, model_name={cost_rejected!r}"
            )
        impossible = saw_assignment and not options and not saw_eventual and not waits
        return options, waits, impossible

    def _fits_static_limits(
        self,
        assignment: ModelAssignment,
        capacity: ModelCapacityState,
    ) -> bool:
        return not capacity.spec.limits.fit(
            total_reserved_tokens=assignment.total_reserved_tokens,
            output_tokens=assignment.estimated_output_tokens,
        )

    def _violates_cost_policy(self, assignment: ModelAssignment) -> bool:
        return self.policy is not None and self.policy.violates_cost(assignment.estimated_cost_cold)

    def _assignment_limit(self, max_assignments: int | None) -> int:
        configured = 32 if self.policy is None else int(self.policy.max_parallel_subrequests)
        if max_assignments is None:
            return max(1, configured)
        return max(1, min(configured, max_assignments))

    @staticmethod
    def _ready_units(
        plan: ExecutionPlan,
        *,
        completed: set[str],
        unavailable: set[str],
    ) -> tuple[SchedulableUnit, ...]:
        ready: list[SchedulableUnit] = [
            unit for unit in plan.work_units if unit.id not in unavailable
        ]
        for unit in plan.reduce_units:
            if unit.id in unavailable:
                continue
            if all(chunk_id in completed for chunk_id in unit.chunk_unit_ids):
                ready.append(unit)
        return tuple(ready)

    @staticmethod
    def _merge_waits(
        *,
        current_wait: float | None,
        current_units: set[str],
        waits: Sequence[tuple[float, str]],
    ) -> tuple[float, set[str]]:
        best = current_wait
        unit_ids = set(current_units)
        for wait, unit_id in waits:
            if best is None or wait < best:
                best = wait
                unit_ids = {unit_id}
            elif wait == best:
                unit_ids.add(unit_id)
        return best if best is not None else 0.0, unit_ids


def _min_wait(current: float | None, candidate: float) -> float:
    if current is None:
        return candidate
    return min(current, candidate)


__all__ = [
    "CapacityTimeoutError",
    "ScheduleDecision",
    "ScheduledAssignment",
    "Scheduler",
]
