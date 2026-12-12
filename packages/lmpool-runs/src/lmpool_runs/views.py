from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from lmpool.config import parse_pool_config
from lmpool.planning.explanation import ForecastConfidence

from lmpool_runs.stopping import AcceptanceProgress, ExclusionView

if TYPE_CHECKING:
    from lmpool_runs.evidence import ChildAssociation


class RunStatus(StrEnum):
    PENDING = "pending"
    PLANNING = "planning"
    READY = "ready"
    RUNNING = "running"
    WAITING = "waiting"
    SUCCEEDED = "succeeded"
    PARTIALLY_FAILED = "partially_failed"
    FAILED = "failed"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELLED = "cancelled"


class WorkStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"
    EXCLUDED = "excluded"


class RerunSelection(StrEnum):
    FAILED = "failed"
    ALL = "all"


_TERMINAL_RUN_STATUSES = frozenset(
    {RunStatus.SUCCEEDED, RunStatus.PARTIALLY_FAILED, RunStatus.FAILED, RunStatus.CANCELLED}
)
_TERMINAL_BATCH_STATUSES = frozenset({"completed", "failed", "cancelled"})


@dataclass(frozen=True, slots=True)
class RunAccepted:
    run_id: str


@dataclass(frozen=True, slots=True)
class RunListView:
    runs: tuple[RunView, ...]
    total: int
    limit: int
    offset: int


@dataclass(frozen=True, slots=True)
class RunView:
    run_id: str
    name: str
    kind: str
    pool_kind: str
    status: RunStatus
    created_at: str
    updated_at: str
    generation: int
    cost: Decimal
    estimated_cost_cold: Decimal
    estimated_cost_warm: Decimal
    estimated_remaining_cold: Decimal
    estimated_remaining_warm: Decimal
    estimated_cost_expected: Decimal | None
    estimated_remaining_expected: Decimal | None
    forecast_sample_count: int
    forecast_confidence: ForecastConfidence


@dataclass(frozen=True, slots=True)
class PartView:
    part_id: str
    status: WorkStatus
    generation: int
    output_revision: int
    output: str | None
    failure_code: str | None
    cost: Decimal


@dataclass(frozen=True, slots=True)
class ProgressView:
    run_id: str
    part_counts: Mapping[WorkStatus, int]
    work_unit_counts: Mapping[WorkStatus, int]
    attempt_counts: Mapping[str, int]
    total_weight: int
    terminal_weight: int
    succeeded_weight: int
    execution_percent: Decimal
    success_percent: Decimal
    denominator_frozen: bool = True
    acceptance: AcceptanceProgress | None = None


@dataclass(frozen=True, slots=True)
class WorkUnitView:
    unit_id: str
    part_id: str
    kind: str
    status: WorkStatus
    generation: int
    needs: tuple[str, ...]
    output: str | None
    failure_code: str | None
    model_name: str | None
    provider: str | None
    cost: Decimal
    input_tokens: int
    cached_input_tokens: int
    cache_write_input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class FailureView:
    part_id: str | None
    code: str
    stage: str
    retryable: bool
    message: str
    model_name: str | None
    provider: str | None
    status_code: int | None = None
    provider_code: str | None = None
    retry_after_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class BallotView:
    ballot_id: str
    part_id: str
    judge_id: str
    generation: int
    match_id: str | None
    candidate_a: str | None
    candidate_b: str | None
    presentation_order: str
    origin_model: str | None
    status: str
    label: str | None
    score: str | None
    recusal_reason: str | None
    payload: Mapping[str, Any] = field(default_factory=dict)
    created_at: str = ""


@dataclass(frozen=True, slots=True)
class AttemptView:
    attempt_id: int
    part_id: str
    unit_id: str
    generation: int
    revision: int
    status: str
    model_name: str | None
    provider: str | None
    cost: Decimal
    failure_code: str | None
    reconciled: str | None


@dataclass(frozen=True, slots=True)
class PartDetailView:
    part_id: str
    status: WorkStatus
    generation: int
    output_revision: int
    logical_weight: int
    logical_item_ids: tuple[str, ...]
    needs: tuple[str, ...]
    input: str
    output: str | None
    failure_code: str | None
    cost: Decimal


@dataclass(frozen=True, slots=True)
class WorkUnitDetailView:
    unit_id: str
    part_id: str
    kind: str
    status: WorkStatus
    generation: int
    needs: tuple[str, ...]
    input: str
    output: str | None
    failure_code: str | None
    model_name: str | None
    provider: str | None
    cost: Decimal
    input_tokens: int
    cached_input_tokens: int
    cache_write_input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class AttemptDetailView:
    attempt_id: int
    part_id: str
    unit_id: str
    generation: int
    revision: int
    status: str
    model_name: str | None
    provider: str | None
    cost: Decimal
    failure_code: str | None
    failure_message: str | None
    retryable: bool | None
    failure_stage: str | None
    reconciled: str | None
    started_at: str
    finished_at: str | None
    input_tokens: int
    cached_input_tokens: int
    cache_write_input_tokens: int
    output_tokens: int
    output: str | None
    external_attempt_key: str | None
    requested_output_tokens: int | None = None
    finish_reason: str | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class DependencyEdgeView:
    source_id: str
    target_id: str
    entity_type: str


@dataclass(frozen=True, slots=True)
class PoolModelView:
    name: str
    provider: str
    model: str
    max_parallel_requests: int
    context_window: int
    max_output_tokens: int
    tokens_per_minute: int | None
    requests_per_minute: int | None


@dataclass(frozen=True, slots=True)
class JobPreview:
    name: str
    kind: str
    pool_kind: str
    logical_items: tuple[tuple[str, int], ...]
    dependencies: tuple[DependencyEdgeView, ...]
    models: tuple[PoolModelView, ...]
    plan: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class RunEvent:
    sequence: int
    run_id: str
    generation: int
    occurred_at: str
    kind: str
    entity_type: str
    entity_id: str | None
    payload: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RunMonitorView:
    run: RunView
    progress: ProgressView
    parts: tuple[PartDetailView, ...]
    work_units: tuple[WorkUnitDetailView, ...]
    attempts: tuple[AttemptDetailView, ...]
    failures: tuple[FailureView, ...]
    dependencies: tuple[DependencyEdgeView, ...]
    models: tuple[PoolModelView, ...]
    latest_event_sequence: int


@dataclass(frozen=True, slots=True)
class RevisionView:
    revision: int
    semantic_fingerprint: str
    pool_fingerprint: str
    created_at: str


@dataclass(frozen=True, slots=True)
class RunResult:
    run_id: str
    status: RunStatus
    items: Mapping[str, str]
    failures: tuple[FailureView, ...]
    ballots: tuple[BallotView, ...] = ()
    parts: tuple[PartView, ...] = ()
    work_units: tuple[WorkUnitView, ...] = ()
    exclusions: tuple[ExclusionView, ...] = ()
    acceptance: AcceptanceProgress | None = None
    child_associations: tuple[ChildAssociation, ...] = field(
        default=(), repr=False, metadata={"serialize": False}
    )


def _percent(numerator: int, denominator: int) -> Decimal:
    if denominator == 0:
        return Decimal(0)
    return Decimal(numerator) * Decimal(100) / Decimal(denominator)


def _pool_model_views(payload: object) -> tuple[PoolModelView, ...]:
    if not isinstance(payload, Mapping) or not payload:
        return ()
    config = parse_pool_config(payload, source="stored pool revision", interpolate_env=False)
    return tuple(
        PoolModelView(
            name=model.name,
            provider=model.provider,
            model=model.model,
            max_parallel_requests=model.limits.max_parallel_requests,
            context_window=model.limits.context_window,
            max_output_tokens=model.limits.max_output_tokens,
            tokens_per_minute=model.limits.tokens_per_minute,
            requests_per_minute=model.limits.requests_per_minute,
        )
        for model in config.models
    )


def _attempt_detail_from_row(row: sqlite3.Row) -> AttemptDetailView:
    return AttemptDetailView(
        attempt_id=int(row["attempt_id"]),
        part_id=str(row["part_id"]),
        unit_id=str(row["unit_id"]),
        generation=int(row["generation"]),
        revision=int(row["revision"]),
        status=str(row["status"]),
        model_name=row["model_name"],
        provider=row["provider"],
        cost=Decimal(str(row["cost"])),
        failure_code=row["failure_code"],
        failure_message=row["failure_message"],
        retryable=None if row["retryable"] is None else bool(row["retryable"]),
        failure_stage=row["failure_stage"],
        reconciled=row["reconciled"],
        started_at=str(row["started_at"]),
        finished_at=row["finished_at"],
        input_tokens=int(row["input_tokens"]),
        cached_input_tokens=int(row["cached_input_tokens"]),
        cache_write_input_tokens=int(row["cache_write_input_tokens"]),
        output_tokens=int(row["output_tokens"]),
        output=row["output_text"],
        external_attempt_key=row["external_attempt_key"],
        requested_output_tokens=row["requested_output_tokens"],
        finish_reason=row["finish_reason"],
        reasoning_tokens=row["reasoning_tokens"],
    )


def _progress_view(
    run_id: str,
    parts: Sequence[PartDetailView],
    work_units: Sequence[WorkUnitDetailView],
    attempts: Sequence[AttemptDetailView],
) -> ProgressView:
    part_counts = {status: 0 for status in WorkStatus}
    unit_counts = {status: 0 for status in WorkStatus}
    attempt_counts: dict[str, int] = {}
    for part in parts:
        part_counts[part.status] += 1
    for unit in work_units:
        unit_counts[unit.status] += 1
    for attempt in attempts:
        attempt_counts[attempt.status] = attempt_counts.get(attempt.status, 0) + 1
    terminal = {
        WorkStatus.SUCCEEDED,
        WorkStatus.FAILED,
        WorkStatus.CANCELLED,
        WorkStatus.BLOCKED,
        WorkStatus.EXCLUDED,
    }
    total_weight = sum(part.logical_weight for part in parts)
    terminal_weight = sum(part.logical_weight for part in parts if part.status in terminal)
    succeeded_weight = sum(
        part.logical_weight for part in parts if part.status is WorkStatus.SUCCEEDED
    )
    return ProgressView(
        run_id=run_id,
        part_counts=part_counts,
        work_unit_counts=unit_counts,
        attempt_counts=attempt_counts,
        total_weight=total_weight,
        terminal_weight=terminal_weight,
        succeeded_weight=succeeded_weight,
        execution_percent=_percent(terminal_weight, total_weight),
        success_percent=_percent(succeeded_weight, total_weight),
    )
