
from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import Protocol

from lmpool.planning.plan import ExecutionPlan, ModelAssignment, ReduceUnit, WorkUnit


class ForecastConfidence(StrEnum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True, slots=True)
class CostForecast:
    expected_cost: Decimal
    sample_count: int
    confidence: ForecastConfidence


class CostForecastProvider(Protocol):
    def forecast(self, plan: ExecutionPlan) -> CostForecast | None: ...


@dataclass(frozen=True, slots=True)
class PartDecision:
    part_id: str | None
    strategy: str
    reason_code: str


@dataclass(frozen=True, slots=True)
class RejectedModelPreview:
    model_name: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class CandidateModelPreview:
    model_name: str
    estimated_cost_cold: Decimal
    estimated_cost_warm: Decimal
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cached_input_tokens: int
    total_reserved_tokens: int
    is_primary: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "estimated_cost_cold": str(self.estimated_cost_cold),
            "estimated_cost_warm": str(self.estimated_cost_warm),
            "estimated_input_tokens": self.estimated_input_tokens,
            "estimated_output_tokens": self.estimated_output_tokens,
            "estimated_cached_input_tokens": self.estimated_cached_input_tokens,
            "total_reserved_tokens": self.total_reserved_tokens,
            "is_primary": self.is_primary,
        }


@dataclass(frozen=True, slots=True)
class UnitPlanPreview:
    unit_id: str
    unit_kind: str
    input_tokens: int
    content_tokens: int
    requested_output_tokens: int | None
    candidate_models: tuple[CandidateModelPreview, ...] = field(default_factory=tuple)
    failover_options: tuple[str, ...] = field(default_factory=tuple)
    rejected_models: tuple[RejectedModelPreview, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "unit_id": self.unit_id,
            "unit_kind": self.unit_kind,
            "input_tokens": self.input_tokens,
            "content_tokens": self.content_tokens,
            "requested_output_tokens": self.requested_output_tokens,
            "candidate_models": [candidate.to_dict() for candidate in self.candidate_models],
            "failover_options": list(self.failover_options),
            "rejected_models": [rejected.to_dict() for rejected in self.rejected_models],
        }


@dataclass(frozen=True, slots=True)
class PartPlanPreview:
    part_id: str | None
    strategy: str
    strategy_reason: str
    estimated_cost_min: Decimal
    estimated_cost_max: Decimal
    estimated_reserved_tokens: int
    expected_parallel_waves: int
    candidate_models: tuple[str, ...] = field(default_factory=tuple)
    failover_options: tuple[str, ...] = field(default_factory=tuple)
    unit_previews: tuple[UnitPlanPreview, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "part_id": self.part_id,
            "strategy": self.strategy,
            "strategy_reason": self.strategy_reason,
            "estimated_cost_min": str(self.estimated_cost_min),
            "estimated_cost_max": str(self.estimated_cost_max),
            "estimated_reserved_tokens": self.estimated_reserved_tokens,
            "expected_parallel_waves": self.expected_parallel_waves,
            "candidate_models": list(self.candidate_models),
            "failover_options": list(self.failover_options),
            "unit_previews": [unit.to_dict() for unit in self.unit_previews],
        }


@dataclass(frozen=True, slots=True)
class PlanPreview:
    plan: ExecutionPlan
    estimated_cost_min: Decimal
    estimated_cost_max: Decimal
    cost_bound: str = "pessimistic"
    part_previews: tuple[PartPlanPreview, ...] = field(default_factory=tuple)
    forecast: CostForecast | None = None
    tokenization_basis: str = "unknown"

    @property
    def estimated_cost_cold_max(self) -> Decimal:
        return self.estimated_cost_max

    @property
    def estimated_cost_warm_max(self) -> Decimal:
        return self.plan.estimated_cost_warm_max

    @property
    def enforced_cost(self) -> Decimal:
        if self.cost_bound == "optimistic":
            return self.estimated_cost_min
        return self.estimated_cost_max

    def to_dict(self, *, include_plan: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "estimated_cost_min": str(self.estimated_cost_min),
            "estimated_cost_max": str(self.estimated_cost_max),
            "cost_bound": self.cost_bound,
            "estimated_cost_cold_max": str(self.estimated_cost_cold_max),
            "estimated_cost_warm_max": str(self.estimated_cost_warm_max),
            "forecast": None
            if self.forecast is None
            else {
                "expected_cost": str(self.forecast.expected_cost),
                "sample_count": self.forecast.sample_count,
                "confidence": self.forecast.confidence.value,
            },
            "part_previews": [preview.to_dict() for preview in self.part_previews],
            "tokenization_basis": self.tokenization_basis,
        }
        if include_plan:
            payload["plan"] = _plan_to_dict(self.plan)
        return payload

    def to_json(
        self,
        *,
        include_plan: bool = True,
        indent: int | None = 2,
        sort_keys: bool = True,
    ) -> str:
        return json.dumps(
            self.to_dict(include_plan=include_plan),
            indent=indent,
            sort_keys=sort_keys,
        )

    def summary(self) -> str:
        lines = [
            "Plan preview",
            f"Tokenization: {self.tokenization_basis}",
            "Estimated cost: "
            f"{self.estimated_cost_cold_max} cold maximum · "
            f"{self.estimated_cost_warm_max} warm maximum · "
            + (
                "expected unavailable (confidence: none)"
                if self.forecast is None
                else f"{self.forecast.expected_cost} expected "
                f"(confidence: {self.forecast.confidence.value}, "
                f"n={self.forecast.sample_count})"
            ),
            f"Enforced on the {self.cost_bound} bound: {self.enforced_cost}",
            f"Work units: {len(self.plan.work_units)}",
            f"Reduce units: {len(self.plan.reduce_units)}",
        ]
        for preview in self.part_previews:
            label = "Single request" if preview.part_id is None else f"Part {preview.part_id!r}"
            lines.append(f"{label}: {_strategy_label(preview.strategy)}")
            lines.append(f"  Why: {preview.strategy_reason}")
            lines.append(
                f"  Estimated cost: {preview.estimated_cost_min} - {preview.estimated_cost_max}"
            )
            lines.append(f"  Estimated reserved tokens: {preview.estimated_reserved_tokens}")
            lines.append(f"  Expected parallel waves: {preview.expected_parallel_waves}")
            lines.append(
                "  Candidate models: "
                + (", ".join(preview.candidate_models) if preview.candidate_models else "-")
            )
            lines.append(
                "  Failover options: "
                + (", ".join(preview.failover_options) if preview.failover_options else "-")
            )
            for unit in preview.unit_previews:
                lines.append(f"  Unit {unit.unit_id} [{unit.unit_kind}]")
                lines.append(
                    "    Candidates: "
                    + (
                        ", ".join(
                            _candidate_label(candidate) for candidate in unit.candidate_models
                        )
                        if unit.candidate_models
                        else "-"
                    )
                )
                lines.append(
                    "    Rejected models: "
                    + (
                        "; ".join(_rejected_label(rejected) for rejected in unit.rejected_models)
                        if unit.rejected_models
                        else "-"
                    )
                )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def build_plan_preview(
    *,
    plan: ExecutionPlan,
    decisions: Sequence[PartDecision],
    cost_bound: str,
    parallel_waves: Callable[[Sequence[WorkUnit]], int],
    tokenization_basis: str,
) -> PlanPreview:
    return PlanPreview(
        plan=plan,
        estimated_cost_min=plan.estimated_cost_min,
        estimated_cost_max=plan.estimated_cost_max,
        cost_bound=cost_bound,
        tokenization_basis=tokenization_basis,
        part_previews=tuple(
            _build_part_preview(plan=plan, decision=decision, parallel_waves=parallel_waves)
            for decision in decisions
        ),
    )


def _build_part_preview(
    *,
    plan: ExecutionPlan,
    decision: PartDecision,
    parallel_waves: Callable[[Sequence[WorkUnit]], int],
) -> PartPlanPreview:
    if decision.part_id is None:
        work_units = tuple(plan.work_units)
        reduce_units: tuple[ReduceUnit, ...] = ()
    else:
        work_units = tuple(unit for unit in plan.work_units if unit.part_id == decision.part_id)
        reduce_units = tuple(unit for unit in plan.reduce_units if unit.part_id == decision.part_id)

    unit_previews = tuple(_unit_preview(unit) for unit in (*work_units, *reduce_units))
    cost_min, cost_max = _cost_range(unit_previews)
    return PartPlanPreview(
        part_id=decision.part_id,
        strategy=decision.strategy,
        strategy_reason=reason_label(decision.reason_code),
        estimated_cost_min=cost_min,
        estimated_cost_max=cost_max,
        estimated_reserved_tokens=sum(
            _primary_reserved_tokens(preview) for preview in unit_previews
        ),
        expected_parallel_waves=parallel_waves(work_units),
        candidate_models=_unique_strings(
            candidate.model_name
            for preview in unit_previews
            for candidate in preview.candidate_models
        ),
        failover_options=_unique_strings(
            model_name for preview in unit_previews for model_name in preview.failover_options
        ),
        unit_previews=unit_previews,
    )


def _unit_preview(unit: WorkUnit | ReduceUnit) -> UnitPlanPreview:
    candidate_models = tuple(
        CandidateModelPreview(
            model_name=assignment.model_name,
            estimated_cost_cold=assignment.estimated_cost_cold,
            estimated_cost_warm=assignment.estimated_cost_warm,
            estimated_input_tokens=assignment.estimated_input_tokens,
            estimated_output_tokens=assignment.estimated_output_tokens,
            estimated_cached_input_tokens=assignment.estimated_cached_input_tokens,
            total_reserved_tokens=assignment.total_reserved_tokens,
            is_primary=index == 0,
        )
        for index, assignment in enumerate(unit.candidate_assignments)
    )
    return UnitPlanPreview(
        unit_id=unit.id,
        unit_kind=unit.kind,
        input_tokens=unit.input_tokens,
        content_tokens=unit.content_tokens if isinstance(unit, WorkUnit) else 0,
        requested_output_tokens=unit.requested_output_tokens,
        candidate_models=candidate_models,
        failover_options=tuple(candidate.model_name for candidate in candidate_models[1:]),
        rejected_models=tuple(
            RejectedModelPreview(model_name=rejected.model_name, reasons=rejected.reasons)
            for rejected in unit.rejected_models
        ),
    )


def _cost_range(unit_previews: Sequence[UnitPlanPreview]) -> tuple[Decimal, Decimal]:
    total_min = Decimal("0")
    total_max = Decimal("0")
    for preview in unit_previews:
        costs = [candidate.estimated_cost_cold for candidate in preview.candidate_models]
        if not costs:
            continue
        total_min += min(costs)
        total_max += max(costs)
    return total_min, total_max


def _primary_reserved_tokens(unit_preview: UnitPlanPreview) -> int:
    if not unit_preview.candidate_models:
        return 0
    return unit_preview.candidate_models[0].total_reserved_tokens


def _unique_strings(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return tuple(ordered)


def _candidate_label(candidate: CandidateModelPreview) -> str:
    prefix = "*" if candidate.is_primary else ""
    return (
        f"{prefix}{candidate.model_name} "
        f"(cold={candidate.estimated_cost_cold}, warm={candidate.estimated_cost_warm}, "
        f"reserved={candidate.total_reserved_tokens})"
    )


def _rejected_label(rejected: RejectedModelPreview) -> str:
    reasons = ", ".join(reason_label(reason) for reason in rejected.reasons)
    return f"{rejected.model_name} ({reasons})"


REASON_LABELS: dict[str, str] = {
    "requested_output_tokens_exceeds_model_max": "requested output exceeds max_output_tokens",
    "context_window_exceeded": "context window exceeded",
    "tokens_per_minute_exceeded": "tokens_per_minute exceeded",
    "no_context_after_output_reservation": ("no context remains after the output reservation"),
    "fixed_input_exceeds_effective_context": (
        "fixed input already exceeds the effective context window"
    ),
    "fixed_input_exceeds_context_after_output_reservation": (
        "fixed input plus the output reservation exceeds the effective context window"
    ),
    "tokens_per_minute_below_request_shape": (
        "tokens_per_minute cannot admit even one request of this shape"
    ),
    "single_request": "single request planning uses one executable unit",
    "splitting_disabled": "part fits whole and splitting is disabled by policy",
    "split_strategy_fit_only": "part fits whole and split_strategy='fit_only' keeps it whole",
    "part_not_splittable": "part fits whole and is not marked splittable",
    "structured_response_format": "structured response requests stay whole",
    "below_min_tokens": "part fits whole and is below the throughput split threshold",
    "parallelism_disabled": (
        "throughput splitting is disabled because max_parallel_subrequests <= 1"
    ),
    "objective_cheapest": "objective='cheapest' keeps a whole-fitting part whole",
    "single_chunk": "optional split produced only one chunk, so whole execution stayed selected",
    "split_cost_above_whole": "optional split cost was higher than whole-part execution",
    "split_cost_above_whole_with_budget": (
        "optional split cost was higher than whole-part execution while a request budget was set"
    ),
    "heuristic_not_clear_win": "split execution was not a clear throughput win",
    "missing_reduce_unit": "split preview had no reduce unit",
    "split_required": "whole part could not fit any eligible model",
    "throughput_split": "planner estimated a clear throughput win for splitting",
    "whole_fit": "whole part execution remained the best option",
    "RequestTooLargeError": (
        "optional split could not fit every split stage on the configured models"
    ),
    "ModelFitError": "optional split could not satisfy model-fit constraints",
}


def reason_label(reason: str) -> str:
    return REASON_LABELS.get(reason, reason)


def _strategy_label(strategy: str) -> str:
    labels = {
        "whole_fit": "whole",
        "split_required": "required split",
        "throughput_split": "throughput split",
    }
    return labels.get(strategy, strategy)


def _plan_to_dict(plan: ExecutionPlan) -> dict[str, object]:
    return {
        "estimated_cost_min": str(plan.estimated_cost_min),
        "estimated_cost_max": str(plan.estimated_cost_max),
        "all_unit_ids": list(plan.all_unit_ids),
        "work_units": [_work_unit_to_dict(unit) for unit in plan.work_units],
        "reduce_units": [_reduce_unit_to_dict(unit) for unit in plan.reduce_units],
        "assignments": [_assignment_to_dict(assignment) for assignment in plan.assignments],
    }


def _work_unit_to_dict(unit: WorkUnit) -> dict[str, object]:
    return {
        "id": unit.id,
        "kind": unit.kind,
        "part_id": unit.part_id,
        "chunk_index": unit.chunk_index,
        "input_tokens": unit.input_tokens,
        "content_tokens": unit.content_tokens,
        "requested_output_tokens": unit.requested_output_tokens,
        "candidate_assignments": [
            _assignment_to_dict(assignment) for assignment in unit.candidate_assignments
        ],
    }


def _reduce_unit_to_dict(unit: ReduceUnit) -> dict[str, object]:
    return {
        "id": unit.id,
        "kind": unit.kind,
        "part_id": unit.part_id,
        "chunk_unit_ids": list(unit.chunk_unit_ids),
        "input_tokens": unit.input_tokens,
        "requested_output_tokens": unit.requested_output_tokens,
        "candidate_assignments": [
            _assignment_to_dict(assignment) for assignment in unit.candidate_assignments
        ],
    }


def _assignment_to_dict(assignment: ModelAssignment) -> dict[str, object]:
    return {
        "unit_id": assignment.unit_id,
        "unit_kind": assignment.unit_kind,
        "model_name": assignment.model_name,
        "estimated_input_tokens": assignment.estimated_input_tokens,
        "estimated_output_tokens": assignment.estimated_output_tokens,
        "estimated_cached_input_tokens": assignment.estimated_cached_input_tokens,
        "estimated_cost_cold": str(assignment.estimated_cost_cold),
        "estimated_cost_warm": str(assignment.estimated_cost_warm),
        "total_reserved_tokens": assignment.total_reserved_tokens,
    }


__all__ = [
    "REASON_LABELS",
    "CandidateModelPreview",
    "CostForecast",
    "CostForecastProvider",
    "ForecastConfidence",
    "PartDecision",
    "PartPlanPreview",
    "PlanPreview",
    "RejectedModelPreview",
    "UnitPlanPreview",
    "build_plan_preview",
    "reason_label",
]
