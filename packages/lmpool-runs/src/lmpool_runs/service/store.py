
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from lmpool.contracts import AcceptedUnit
from lmpool.planning.explanation import CostForecast
from lmpool.planning.plan import ExecutionPlan

from lmpool_runs._shared import _offload
from lmpool_runs.ballots import BallotRecord
from lmpool_runs.compilers import CompiledJob
from lmpool_runs.declarative import DeclarativeJobSpec
from lmpool_runs.envelope import WorkloadEnvelope
from lmpool_runs.graph_jobs import GraphNodeBinding, GraphNodeRunView
from lmpool_runs.observer import _DurableExecutionObserver
from lmpool_runs.repository import RunRepository
from lmpool_runs.stopping import AcceptedResultTarget, ExclusionView
from lmpool_runs.views import (
    AttemptDetailView,
    AttemptView,
    BallotView,
    FailureView,
    PartDetailView,
    PartView,
    RerunSelection,
    RevisionView,
    RunEvent,
    RunListView,
    RunMonitorView,
    RunStatus,
    RunView,
    WorkStatus,
    WorkUnitDetailView,
    WorkUnitView,
)

if TYPE_CHECKING:
    from lmpool_batch.models import BatchJobSnapshot

__all__ = [
    "RepositoryRunStore",
    "ResolvedSubmission",
    "RunStore",
]


@runtime_checkable
class RunStore(Protocol):
    def worker_scope(
        self, run_id: str, worker_id: str, generation: int
    ) -> AbstractContextManager[None]: ...


    async def status(self, run_id: str) -> RunView: ...

    async def parts(self, run_id: str) -> tuple[PartView, ...]: ...

    async def ballots(self, run_id: str) -> tuple[BallotView, ...]: ...

    async def exclusions(self, run_id: str) -> tuple[ExclusionView, ...]: ...

    async def graph_node_runs(self, run_id: str) -> tuple[GraphNodeRunView, ...]: ...

    async def sync_graph_child_cost(self, binding: GraphNodeBinding, child_run_id: str) -> None: ...

    async def exclude_pending(
        self,
        run_id: str,
        target: AcceptedResultTarget,
        *,
        expected_generation: int,
        lease_owner: str,
    ) -> bool: ...

    async def part_details(self, run_id: str) -> tuple[PartDetailView, ...]: ...

    async def work_units(self, run_id: str) -> tuple[WorkUnitView, ...]: ...

    async def completed_checkpoints(
        self, run_id: str, unit_ids: Sequence[str]
    ) -> tuple[AcceptedUnit, ...]: ...

    async def work_unit_details(self, run_id: str) -> tuple[WorkUnitDetailView, ...]: ...

    async def attempts(self, run_id: str) -> tuple[AttemptView, ...]: ...

    async def attempt_details(self, run_id: str) -> tuple[AttemptDetailView, ...]: ...

    async def failures(self, run_id: str) -> tuple[FailureView, ...]: ...

    async def list_runs(self, *, limit: int = 100, offset: int = 0) -> RunListView: ...

    async def progress_counts(
        self, run_id: str
    ) -> tuple[
        str,
        Mapping[WorkStatus, int],
        Mapping[WorkStatus, int],
        Mapping[str, int],
        int,
        int,
        int,
    ]: ...

    async def monitor(self, run_id: str) -> RunMonitorView: ...

    async def events(
        self, run_id: str, *, after_sequence: int = 0, limit: int = 500
    ) -> tuple[RunEvent, ...]: ...

    async def revisions(self, run_id: str) -> tuple[RevisionView, ...]: ...

    async def runnable(self) -> tuple[str, ...]: ...


    async def accept_submission(self, submission: ResolvedSubmission) -> str:
        ...

    async def record_revision(
        self,
        run_id: str,
        *,
        spec: DeclarativeJobSpec,
        pool_payload: Mapping[str, Any],
        compiled: CompiledJob,
    ) -> RevisionView: ...

    async def prepare_rerun(
        self,
        run_id: str,
        selection: RerunSelection,
        selected_parts: Sequence[str],
        *,
        lease_owner: str | None = None,
    ) -> None: ...


    async def envelope(self, run_id: str) -> WorkloadEnvelope: ...

    async def submission_semantic_fingerprint(self, run_id: str) -> str: ...

    async def initial_pool_payload(self, run_id: str) -> Mapping[str, Any]: ...

    async def active_pool_payload(self, run_id: str) -> Mapping[str, Any]: ...

    async def active_pool_path(self, run_id: str) -> Path | None: ...

    async def active_revision(self, run_id: str) -> int: ...


    async def claim(self, run_id: str, worker_id: str) -> bool: ...

    async def heartbeat(self, run_id: str, worker_id: str) -> None: ...

    async def assert_lease(self, run_id: str, worker_id: str) -> None: ...

    async def release(self, run_id: str, worker_id: str) -> None: ...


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
        ballots: Sequence[BallotRecord] = (),
    ) -> None: ...

    async def record_failure(
        self,
        run_id: str,
        *,
        code: str,
        stage: str,
        message: str,
        retryable: bool,
        part_id: str | None = None,
        expected_generation: int | None = None,
        status_code: int | None = None,
        provider_code: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None: ...

    async def defer(
        self,
        run_id: str,
        delay_seconds: float,
        *,
        expected_generation: int | None = None,
    ) -> None: ...

    async def cancel_running_attempts(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> None: ...


    async def start_attempt(
        self,
        run_id: str,
        part_id: str,
        *,
        unit_id: str | None = None,
        model_name: str | None = None,
        provider: str | None = None,
        expected_generation: int | None = None,
    ) -> int: ...

    async def finish_attempt(
        self,
        attempt_id: int,
        *,
        status: str,
        model_name: str | None = None,
        provider: str | None = None,
        cost: Decimal = Decimal(0),
        failure_code: str | None = None,
        message: str | None = None,
        retryable: bool | None = None,
        input_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_write_input_tokens: int = 0,
        output_tokens: int = 0,
        output: str | None = None,
        stage: str | None = None,
        status_code: int | None = None,
        provider_code: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None: ...

    async def running_attempt(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> int | None: ...


    async def record_accepted_unit(
        self, run_id: str, unit: AcceptedUnit, *, expected_generation: int | None = None
    ) -> None: ...

    async def store_plan(
        self,
        run_id: str,
        plan: ExecutionPlan,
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

    def durable_observer(
        self,
        run_id: str,
        *,
        generation: int,
        part_id: str | None = None,
        unit_id: str | None = None,
    ) -> _DurableExecutionObserver:
        ...


    async def reconcile_interrupted(
        self, run_id: str, *, expected_generation: int | None = None
    ) -> None:
        ...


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

    async def record_transient_poll_failure(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> int: ...

    async def reset_transient_poll_failures(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class ResolvedSubmission:
    spec: DeclarativeJobSpec
    compiled: CompiledJob
    pool_kind: str
    envelope: WorkloadEnvelope
    pool_payload: Mapping[str, Any]
    document: Mapping[str, Any] | None = None
    graph_binding: GraphNodeBinding | None = None


class RepositoryRunStore:
    __slots__ = ("_repository",)

    def __init__(self, repository: RunRepository) -> None:
        self._repository = repository

    def worker_scope(
        self, run_id: str, worker_id: str, generation: int
    ) -> AbstractContextManager[None]:
        return self._repository.worker_scope(run_id, worker_id, generation)


    async def status(self, run_id: str) -> RunView:
        return await _offload(self._repository.run, run_id)

    async def graph_node_runs(self, run_id: str) -> tuple[GraphNodeRunView, ...]:
        return await _offload(self._repository.graph_node_runs, run_id)

    async def sync_graph_child_cost(self, binding: GraphNodeBinding, child_run_id: str) -> None:
        await _offload(self._repository.sync_graph_child_cost, binding, child_run_id)

    async def parts(self, run_id: str) -> tuple[PartView, ...]:
        return await _offload(self._repository.parts, run_id)

    async def ballots(self, run_id: str) -> tuple[BallotView, ...]:
        return await _offload(self._repository.ballots, run_id)

    async def exclusions(self, run_id: str) -> tuple[ExclusionView, ...]:
        return await _offload(self._repository.exclusions, run_id)

    async def exclude_pending(
        self,
        run_id: str,
        target: AcceptedResultTarget,
        *,
        expected_generation: int,
        lease_owner: str,
    ) -> bool:
        return await _offload(
            self._repository.exclude_pending,
            run_id,
            target,
            expected_generation=expected_generation,
            lease_owner=lease_owner,
        )

    async def part_details(self, run_id: str) -> tuple[PartDetailView, ...]:
        return await _offload(self._repository.part_details, run_id)

    async def work_units(self, run_id: str) -> tuple[WorkUnitView, ...]:
        return await _offload(self._repository.work_units, run_id)

    async def completed_checkpoints(
        self, run_id: str, unit_ids: Sequence[str]
    ) -> tuple[AcceptedUnit, ...]:
        return await _offload(self._repository.completed_checkpoints, run_id, unit_ids)

    async def work_unit_details(self, run_id: str) -> tuple[WorkUnitDetailView, ...]:
        return await _offload(self._repository.work_unit_details, run_id)

    async def attempts(self, run_id: str) -> tuple[AttemptView, ...]:
        return await _offload(self._repository.attempts, run_id)

    async def attempt_details(self, run_id: str) -> tuple[AttemptDetailView, ...]:
        return await _offload(self._repository.attempt_details, run_id)

    async def failures(self, run_id: str) -> tuple[FailureView, ...]:
        return await _offload(self._repository.failures, run_id)

    async def list_runs(self, *, limit: int = 100, offset: int = 0) -> RunListView:
        return await _offload(self._repository.list_runs, limit=limit, offset=offset)

    async def progress_counts(
        self, run_id: str
    ) -> tuple[
        str,
        Mapping[WorkStatus, int],
        Mapping[WorkStatus, int],
        Mapping[str, int],
        int,
        int,
        int,
    ]:
        return await _offload(self._repository.progress_counts, run_id)

    async def monitor(self, run_id: str) -> RunMonitorView:
        return await _offload(self._repository.monitor, run_id)

    async def events(
        self, run_id: str, *, after_sequence: int = 0, limit: int = 500
    ) -> tuple[RunEvent, ...]:
        return await _offload(
            self._repository.events,
            run_id,
            after_sequence=after_sequence,
            limit=limit,
        )

    async def revisions(self, run_id: str) -> tuple[RevisionView, ...]:
        return await _offload(self._repository.revisions, run_id)

    async def runnable(self) -> tuple[str, ...]:
        return await _offload(self._repository.runnable)


    async def accept_submission(self, submission: ResolvedSubmission) -> str:
        return await _offload(
            self._repository.create_submission,
            submission.spec,
            submission.compiled,
            submission.pool_kind,
            envelope=submission.envelope,
            pool_payload=submission.pool_payload,
            document=submission.document,
            graph_binding=submission.graph_binding,
        )

    async def record_revision(
        self,
        run_id: str,
        *,
        spec: DeclarativeJobSpec,
        pool_payload: Mapping[str, Any],
        compiled: CompiledJob,
    ) -> RevisionView:
        return await _offload(
            self._repository.record_revision,
            run_id,
            spec=spec,
            pool_payload=pool_payload,
            compiled=compiled,
        )

    async def prepare_rerun(
        self,
        run_id: str,
        selection: RerunSelection,
        selected_parts: Sequence[str],
        *,
        lease_owner: str | None = None,
    ) -> None:
        await _offload(
            self._repository.prepare,
            run_id,
            selection,
            selected_parts,
            lease_owner=lease_owner,
        )


    async def envelope(self, run_id: str) -> WorkloadEnvelope:
        return await _offload(self._repository.envelope, run_id)

    async def submission_semantic_fingerprint(self, run_id: str) -> str:
        return await _offload(self._repository.submission_semantic_fingerprint, run_id)

    async def initial_pool_payload(self, run_id: str) -> Mapping[str, Any]:
        return await _offload(self._repository.initial_pool_payload, run_id)

    async def active_pool_payload(self, run_id: str) -> Mapping[str, Any]:
        return await _offload(self._repository.active_pool_payload, run_id)

    async def active_pool_path(self, run_id: str) -> Path | None:
        return await _offload(self._repository.active_pool_path, run_id)

    async def active_revision(self, run_id: str) -> int:
        return await _offload(self._repository.active_revision, run_id)


    async def claim(self, run_id: str, worker_id: str) -> bool:
        return await _offload(self._repository.claim, run_id, worker_id)

    async def heartbeat(self, run_id: str, worker_id: str) -> None:
        await _offload(self._repository.heartbeat, run_id, worker_id)

    async def assert_lease(self, run_id: str, worker_id: str) -> None:
        await _offload(self._repository.assert_lease, run_id, worker_id)

    async def release(self, run_id: str, worker_id: str) -> None:
        await _offload(self._repository.release, run_id, worker_id)


    async def transition_run(
        self,
        run_id: str,
        status: RunStatus,
        *,
        expected_generation: int | None = None,
    ) -> None:
        await _offload(
            self._repository.transition_run,
            run_id,
            status,
            expected_generation=expected_generation,
        )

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
        ballots: Sequence[BallotRecord] = (),
    ) -> None:
        await _offload(
            self._repository.transition_part,
            run_id,
            part_id,
            status,
            output=output,
            failure_code=failure_code,
            cost=cost,
            expected_generation=expected_generation,
            ballots=ballots,
        )

    async def record_failure(
        self,
        run_id: str,
        *,
        code: str,
        stage: str,
        message: str,
        retryable: bool,
        part_id: str | None = None,
        expected_generation: int | None = None,
        status_code: int | None = None,
        provider_code: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        await _offload(
            self._repository.record_failure,
            run_id,
            code=code,
            stage=stage,
            message=message,
            retryable=retryable,
            part_id=part_id,
            expected_generation=expected_generation,
            status_code=status_code,
            provider_code=provider_code,
            retry_after_seconds=retry_after_seconds,
        )

    async def defer(
        self,
        run_id: str,
        delay_seconds: float,
        *,
        expected_generation: int | None = None,
    ) -> None:
        await _offload(
            self._repository.defer,
            run_id,
            delay_seconds,
            expected_generation=expected_generation,
        )

    async def cancel_running_attempts(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> None:
        await _offload(
            self._repository.cancel_running_attempts,
            run_id,
            part_id,
            expected_generation=expected_generation,
        )


    async def start_attempt(
        self,
        run_id: str,
        part_id: str,
        *,
        unit_id: str | None = None,
        model_name: str | None = None,
        provider: str | None = None,
        expected_generation: int | None = None,
    ) -> int:
        return await _offload(
            self._repository.start_attempt,
            run_id,
            part_id,
            unit_id=unit_id,
            model_name=model_name,
            provider=provider,
            expected_generation=expected_generation,
        )

    async def finish_attempt(
        self,
        attempt_id: int,
        *,
        status: str,
        model_name: str | None = None,
        provider: str | None = None,
        cost: Decimal = Decimal(0),
        failure_code: str | None = None,
        message: str | None = None,
        retryable: bool | None = None,
        input_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_write_input_tokens: int = 0,
        output_tokens: int = 0,
        output: str | None = None,
        stage: str | None = None,
        status_code: int | None = None,
        provider_code: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        await _offload(
            self._repository.finish_attempt,
            attempt_id,
            status=status,
            model_name=model_name,
            provider=provider,
            cost=cost,
            failure_code=failure_code,
            message=message,
            retryable=retryable,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_write_input_tokens=cache_write_input_tokens,
            output_tokens=output_tokens,
            output=output,
            stage=stage,
            status_code=status_code,
            provider_code=provider_code,
            retry_after_seconds=retry_after_seconds,
        )

    async def running_attempt(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> int | None:
        return await _offload(
            self._repository.running_attempt,
            run_id,
            part_id,
            expected_generation=expected_generation,
        )


    async def record_accepted_unit(
        self, run_id: str, unit: AcceptedUnit, *, expected_generation: int | None = None
    ) -> None:
        await _offload(
            self._repository.record_completed_unit,
            run_id,
            unit,
            expected_generation=expected_generation,
        )

    async def store_plan(
        self,
        run_id: str,
        plan: ExecutionPlan,
        *,
        expected_generation: int | None = None,
    ) -> None:
        await _offload(
            self._repository.store_plan,
            run_id,
            plan,
            expected_generation=expected_generation,
        )

    async def record_plan_cost(
        self,
        run_id: str,
        plan: ExecutionPlan,
        *,
        forecast: CostForecast | None = None,
        expected_generation: int | None = None,
    ) -> None:
        await _offload(
            self._repository.record_plan_cost,
            run_id,
            plan,
            forecast=forecast,
            expected_generation=expected_generation,
        )

    async def record_graph_plan_cost(
        self,
        run_id: str,
        unit_id: str,
        plan: ExecutionPlan,
        *,
        forecast: CostForecast | None,
        expected_generation: int,
    ) -> bool:
        return await _offload(
            self._repository.record_graph_plan_cost,
            run_id,
            unit_id,
            plan,
            forecast=forecast,
            expected_generation=expected_generation,
        )

    def durable_observer(
        self,
        run_id: str,
        *,
        generation: int,
        part_id: str | None = None,
        unit_id: str | None = None,
    ) -> _DurableExecutionObserver:
        return _DurableExecutionObserver(
            self._repository,
            run_id,
            generation=generation,
            part_id=part_id,
            unit_id=unit_id,
        )


    async def reconcile_interrupted(
        self, run_id: str, *, expected_generation: int | None = None
    ) -> None:
        await _offload(
            self._repository.reconcile_interrupted,
            run_id,
            expected_generation=expected_generation,
        )


    async def batch_snapshot(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> str | None:
        return await _offload(
            self._repository.batch_snapshot,
            run_id,
            part_id,
            expected_generation=expected_generation,
        )

    async def save_batch_snapshot(
        self,
        run_id: str,
        part_id: str,
        snapshot_json: str,
        *,
        expected_generation: int | None = None,
        lease_owner: str | None = None,
    ) -> None:
        await _offload(
            self._repository.save_batch_snapshot,
            run_id,
            part_id,
            snapshot_json,
            expected_generation=expected_generation,
            lease_owner=lease_owner,
        )

    async def reconcile_batch_attempts(
        self,
        run_id: str,
        part_id: str,
        snapshot: BatchJobSnapshot,
        *,
        expected_generation: int | None = None,
    ) -> None:
        await _offload(
            self._repository.reconcile_batch_attempts,
            run_id,
            part_id,
            snapshot,
            expected_generation=expected_generation,
        )

    async def record_transient_poll_failure(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> int:
        return await _offload(
            self._repository.record_transient_poll_failure,
            run_id,
            part_id,
            expected_generation=expected_generation,
        )

    async def reset_transient_poll_failures(
        self, run_id: str, part_id: str, *, expected_generation: int | None = None
    ) -> None:
        await _offload(
            self._repository.reset_transient_poll_failures,
            run_id,
            part_id,
            expected_generation=expected_generation,
        )
