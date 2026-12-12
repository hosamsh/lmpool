from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Protocol

from lmpool.backends.base import BackendResult
from lmpool.contracts import AcceptedUnit
from lmpool.costing import estimate_cost
from lmpool.model import ModelSpec
from lmpool.planning.plan import ModelAssignment, ReduceRequest, WorkUnit
from lmpool.response import Usage

if TYPE_CHECKING:
    from lmpool.scheduling.scheduler import ScheduledAssignment

ExecutableUnit = WorkUnit | ReduceRequest

ResultValidator = Callable[[str | None, str], str | None]


class ExecutionObserver(Protocol):
    async def attempt_started(self, assignment: Assignment, attempt: int) -> None: ...

    async def attempt_succeeded(
        self, assignment: Assignment, attempt: int, result: BackendResult
    ) -> None: ...

    async def attempt_failed(
        self,
        assignment: Assignment,
        attempt: int,
        error: BaseException,
        usage: Usage | None,
        *,
        finish_reason: str | None = None,
        reasoning_tokens: int | None = None,
    ) -> None: ...

    async def attempt_deferred(self, assignment: Assignment, attempt: int) -> None: ...


class ExecutionError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Assignment:
    work_unit: ExecutableUnit
    model_spec: ModelSpec
    assignment: ModelAssignment
    original: ScheduledAssignment | None = None


@dataclass(frozen=True, slots=True)
class Completed:
    assignment: Assignment
    result: BackendResult
    checkpoint: AcceptedUnit | None = None

    @property
    def cost(self) -> Decimal:
        return (
            self.checkpoint.cost
            if self.checkpoint is not None
            else cost_for(self.assignment.model_spec, self.result.usage)
        )


@dataclass(frozen=True, slots=True)
class WastedCall:
    part_id: str | None
    model_spec: ModelSpec
    usage: Usage


def cost_for(model_spec: ModelSpec, usage: Usage) -> Decimal:
    return estimate_cost(
        model_spec.pricing,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        cache_write_input_tokens=usage.cache_write_input_tokens,
    )


def result_part_id(item: Completed) -> str:
    part_id = item.assignment.work_unit.part_id
    if part_id is None:
        raw = item.result.raw_metadata.get("part_id")
        part_id = None if raw is None else str(raw)
    if part_id is None:
        raise ExecutionError("Multipart backend result is missing a part id.")
    return part_id


def result_chunk_index(item: Completed) -> int | None:
    chunk_index = item.assignment.work_unit.chunk_index
    if chunk_index is not None:
        return chunk_index
    raw = item.result.raw_metadata.get("chunk_index")
    if raw is None or not isinstance(raw, (int, str)):
        return None
    try:
        return int(raw)
    except ValueError as error:
        raise ExecutionError(
            f"Backend returned a non-numeric chunk_index {raw!r} for "
            f"unit {item.assignment.work_unit.id!r}."
        ) from error


def completed_unit_id(result: Completed) -> str:
    original = result.assignment.original
    if original is not None:
        return original.unit_id
    return result.assignment.work_unit.id


def accepted_unit(result: Completed) -> AcceptedUnit:
    if result.checkpoint is not None:
        return result.checkpoint
    model = result.assignment.model_spec
    return AcceptedUnit(
        unit_id=completed_unit_id(result),
        part_id=result.assignment.work_unit.part_id,
        chunk_index=result_chunk_index_quiet(result),
        model_name=model.name,
        provider_model=result.result.model_name,
        provider=model.provider,
        content=result.result.content or "",
        usage=result.result.usage,
        cost=result.cost,
        metadata=result.result.raw_metadata,
    )


def result_chunk_index_quiet(item: Completed) -> int | None:
    chunk_index = item.assignment.work_unit.chunk_index
    if chunk_index is not None:
        return chunk_index
    raw = item.result.raw_metadata.get("chunk_index")
    if raw is None or not isinstance(raw, (int, str)):
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def work_label(work_unit: ExecutableUnit) -> str:
    part_id = work_unit.part_id
    return part_id if part_id is not None else "single"


def call_context(assignment: Assignment, model_name: str, attempt: int) -> dict[str, object]:
    work_unit = assignment.work_unit
    return {
        "unit_id": work_unit.id,
        "unit_kind": work_unit.kind,
        "part_id": work_unit.part_id,
        "model_name": model_name,
        "attempt": attempt,
    }


__all__ = [
    "AcceptedUnit",
    "Assignment",
    "Completed",
    "ExecutableUnit",
    "ExecutionError",
    "ExecutionObserver",
    "ResultValidator",
    "WastedCall",
    "accepted_unit",
    "call_context",
    "completed_unit_id",
    "cost_for",
    "result_chunk_index",
    "result_part_id",
    "work_label",
]
