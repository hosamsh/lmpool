
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from lmpool.request import Message


UnitKind = Literal["single", "part", "chunk", "reduce"]


@dataclass(frozen=True, slots=True)
class ModelAssignment:
    unit_id: str
    unit_kind: UnitKind
    model_name: str
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cached_input_tokens: int
    estimated_cost_cold: Decimal
    estimated_cost_warm: Decimal
    total_reserved_tokens: int


@dataclass(frozen=True, slots=True)
class RejectedModel:
    model_name: str
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WorkUnit:
    id: str
    kind: Literal["single", "part", "chunk"]
    messages: tuple[Message, ...]
    content: str | None = None
    part_id: str | None = None
    chunk_index: int | None = None
    input_tokens: int = 0
    content_tokens: int = 0
    requested_output_tokens: int | None = None
    candidate_assignments: tuple[ModelAssignment, ...] = field(default_factory=tuple)
    rejected_models: tuple[RejectedModel, ...] = field(default_factory=tuple)
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReduceUnit:
    id: str
    kind: Literal["reduce"]
    part_id: str
    chunk_unit_ids: tuple[str, ...]
    messages: tuple[Message, ...]
    input_tokens: int
    requested_output_tokens: int | None = None
    level: int = 1
    is_final: bool = True
    candidate_assignments: tuple[ModelAssignment, ...] = field(default_factory=tuple)
    rejected_models: tuple[RejectedModel, ...] = field(default_factory=tuple)
    instructions: str | None = None


@dataclass(frozen=True, slots=True)
class ReduceRequest:
    id: str
    part_id: str
    messages: tuple[Message, ...]
    content: str
    input_tokens: int = 0
    requested_output_tokens: int | None = None
    chunk_index: None = None
    candidate_assignments: tuple[ModelAssignment, ...] = field(default_factory=tuple)
    kind: Literal["reduce"] = "reduce"


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    work_units: tuple[WorkUnit, ...]
    reduce_units: tuple[ReduceUnit, ...] = field(default_factory=tuple)
    assignments: tuple[ModelAssignment, ...] = field(default_factory=tuple)
    estimated_cost_min: Decimal = Decimal("0")
    estimated_cost_max: Decimal = Decimal("0")

    @property
    def all_unit_ids(self) -> tuple[str, ...]:
        reduce_ids = tuple(unit.id for unit in self.reduce_units)
        return tuple(unit.id for unit in self.work_units) + reduce_ids

    def assignments_for(self, unit_id: str) -> tuple[ModelAssignment, ...]:
        return tuple(assignment for assignment in self.assignments if assignment.unit_id == unit_id)

    @property
    def estimated_cost_warm_max(self) -> Decimal:
        unit_ids = self.all_unit_ids
        planned_ids = set(unit_ids)
        highest: dict[str, Decimal] = {}
        for assignment in self.assignments:
            if assignment.unit_id not in planned_ids:
                continue
            previous = highest.get(assignment.unit_id)
            if previous is None or assignment.estimated_cost_warm > previous:
                highest[assignment.unit_id] = assignment.estimated_cost_warm
        return sum(
            (highest[unit_id] for unit_id in unit_ids if unit_id in highest),
            start=Decimal(0),
        )


__all__ = [
    "ExecutionPlan",
    "ModelAssignment",
    "ReduceRequest",
    "ReduceUnit",
    "RejectedModel",
    "UnitKind",
    "WorkUnit",
]
