from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from typing import Any

from lmpool.config import PoolKind
from lmpool.contracts import AcceptedUnit
from lmpool.errors import ConfigurationError, ModelUnavailableError
from lmpool.execution.budget_guard import CostBudgetGuard
from lmpool.execution.retry import RetryExhaustedError
from lmpool.planning.plan import ExecutionPlan
from lmpool.pool import OnlinePool
from lmpool.request import CompletionRequest, Part
from lmpool.response import CompletionResponse
from lmpool_batch.pool import BatchPool

from lmpool_runs._shared import (
    COOLING_RETRY_FLOOR_SECONDS,
    GenerationMismatchError,
    WorkerLeaseError,
    _failure_stage,
    _offload,
)
from lmpool_runs.ballots import extract_ballots
from lmpool_runs.compilers import CompiledJob, MaterializedPart
from lmpool_runs.declarative import DeclarativeJobSpec
from lmpool_runs.service.adapters import (
    AdvanceCompleted,
    AdvanceDeferred,
    AdvanceFailed,
    AdvanceResult,
    BatchAxisOperations,
    ContextFactory,
    ExecutionContext,
    ExecutionError,
    FinalizeRun,
    PartFailureSettler,
    PoolResolver,
    RestoredRunSource,
)
from lmpool_runs.service.dependencies import DependencyCoordinator, DependencyScheduling
from lmpool_runs.service.store import RunStore
from lmpool_runs.views import RunStatus, WorkStatus


class OnlineJobAdvance:
    __slots__ = (
        "_batch",
        "_compiled",
        "_cost_budget_guard",
        "_max_attempts",
        "_parts_by_id",
        "_pool",
        "_request",
        "_settle_failure",
        "_store",
    )

    def __init__(
        self,
        *,
        store: RunStore,
        batch: BatchAxisOperations,
        settle_failure: PartFailureSettler,
        pool: OnlinePool | BatchPool,
        request: CompletionRequest,
        parts_by_id: Mapping[str, Part],
        compiled: CompiledJob,
        max_attempts: int,
        cost_budget_guard: CostBudgetGuard | None = None,
    ) -> None:
        self._store = store
        self._batch = batch
        self._settle_failure = settle_failure
        self._pool = pool
        self._request = request
        self._parts_by_id = parts_by_id
        self._compiled = compiled
        self._max_attempts = max_attempts
        self._cost_budget_guard = cost_budget_guard

    async def advance_part(self, context: ExecutionContext, part_id: str) -> AdvanceResult:
        return await self._advance_part(context, self._parts_by_id[part_id])

    async def cancel_parts(self, context: ExecutionContext) -> bool:
        return True

    async def _advance_part(self, context: ExecutionContext, part: Part) -> AdvanceResult:
        run_id = context.run_id
        generation = context.generation
        request = self._request
        compiled = self._compiled
        pool = self._pool
        try:
            local_output = compiled.local_outputs.get(part.id)
            needs = compiled.dependencies.get(part.id, ())
            if needs:
                states = {item.part_id: item for item in await self._store.parts(run_id)}
                source_ids = compiled.dependency_inputs.get(part.id, needs)
                dependency_outputs = {
                    dependency: states[dependency].output for dependency in source_ids
                }
                materialized = (
                    _with_dependency_outputs(part, dependency_outputs)
                    if compiled.dependency_materializer is None
                    else await _offload(
                        compiled.dependency_materializer,
                        part,
                        dependency_outputs,
                        pool.estimator,
                    )
                )
                resolved_part = (
                    materialized.part
                    if isinstance(materialized, MaterializedPart)
                    else materialized
                )
                if resolved_part.id != part.id:
                    raise ConfigurationError("dependency materialization cannot change a part id")
                part = resolved_part
                if isinstance(materialized, MaterializedPart):
                    compiled = replace(
                        compiled,
                        validator=materialized.validator,
                        ballot_extractor=materialized.ballot_extractor,
                    )
                    local_output = materialized.local_output
            if local_output is not None:
                output = local_output
                if compiled.validator is not None:
                    replacement = await _offload(compiled.validator, part.id, output)
                    if replacement is not None:
                        output = replacement
                await self._store.transition_part(
                    run_id,
                    part.id,
                    WorkStatus.SUCCEEDED,
                    output=output,
                    cost=Decimal("0"),
                    expected_generation=generation,
                    ballots=extract_ballots(compiled, part.id, output, ()),
                )
                return AdvanceCompleted(response=CompletionResponse(content=output))
            await self._store.transition_part(
                run_id,
                part.id,
                WorkStatus.RUNNING,
                expected_generation=generation,
            )
            part_request = request if not request.parts else replace(request, parts=(part,))
            if isinstance(pool, BatchPool):
                batch_result = await self._batch.advance_batch_part(
                    run_id, part.id, generation, pool, part_request, compiled, context.worker_id
                )
                if isinstance(batch_result, AdvanceDeferred):
                    await self._store.transition_part(
                        run_id,
                        part.id,
                        WorkStatus.PENDING,
                        expected_generation=generation,
                    )
                    return batch_result
                response = batch_result.response
            else:
                part_plan = await _offload(pool.plan, part_request)
                response = await pool.execute_plan(
                    part_request,
                    part_plan,
                    validate_result=compiled.validator,
                    on_accepted=context.checkpoints.record_accepted,
                    observer=self._store.durable_observer(run_id, generation=generation),
                    max_attempts=self._max_attempts,
                    cost_budget_guard=self._cost_budget_guard,
                    initial_completed=await self._completed_checkpoints(run_id, part_plan),
                )
            item = response.items.get(part.id)
            output = response.content if item is None else item.content
            if output is None:
                raise RuntimeError(f"Execution returned no output for part {part.id!r}")
            model_names = item.model_names if item is not None else response.model_names
            await self._store.transition_part(
                run_id,
                part.id,
                WorkStatus.SUCCEEDED,
                output=output,
                cost=response.cost,
                expected_generation=generation,
                ballots=extract_ballots(compiled, part.id, output, model_names),
            )
            return AdvanceCompleted(response=response)
        except (GenerationMismatchError, WorkerLeaseError):
            raise
        except Exception as exc:
            if isinstance(pool, BatchPool) and await self._batch.part_has_live_provider_batch(
                run_id, part.id, generation
            ):
                raise
            settled = await self._settle_failure(run_id, part.id, generation, exc, pool)
            if settled:
                return AdvanceFailed(error=ExecutionError.capture(exc, stage=_failure_stage(exc)))
            retry_after = _cooling_retry_after(pool)
            return AdvanceDeferred(
                wakeup_in_seconds=COOLING_RETRY_FLOOR_SECONDS
                if retry_after is None
                else max(retry_after, COOLING_RETRY_FLOOR_SECONDS)
            )

    async def _completed_checkpoints(
        self,
        run_id: str,
        plan: ExecutionPlan,
    ) -> tuple[AcceptedUnit, ...]:
        planned = {unit.id: unit for unit in (*plan.work_units, *plan.reduce_units)}
        checkpoints = await self._store.completed_checkpoints(run_id, tuple(planned))
        return tuple(
            replace(
                checkpoint, chunk_index=getattr(planned[checkpoint.unit_id], "chunk_index", None)
            )
            for checkpoint in checkpoints
        )


class OnlineExecutionAdapter:
    __slots__ = (
        "_batch",
        "_context_of",
        "_coordinator",
        "_finalize",
        "_pool_for",
        "_restored_run",
        "_settle_failure",
        "_store",
    )

    def __init__(
        self,
        *,
        store: RunStore,
        coordinator: DependencyCoordinator,
        context_of: ContextFactory,
        finalize: FinalizeRun,
        settle_failure: PartFailureSettler,
        batch: BatchAxisOperations,
        pool_for: PoolResolver,
        restored_run: RestoredRunSource,
    ) -> None:
        self._store = store
        self._coordinator = coordinator
        self._context_of = context_of
        self._finalize = finalize
        self._settle_failure = settle_failure
        self._batch = batch
        self._pool_for = pool_for
        self._restored_run = restored_run

    async def execute_restored(
        self,
        run_id: str,
        generation: int,
        spec: DeclarativeJobSpec,
        compiled: CompiledJob,
        worker_id: str,
    ) -> None:
        active_pool_path = await self._store.active_pool_path(run_id)
        pool = await self._pool_for(run_id, active_pool_path or spec.pool_path)
        await self.execute_job(
            run_id,
            generation,
            compiled,
            pool,
            continue_independent_work=spec.failure.continue_independent_work,
            max_attempts=spec.failure.max_attempts_per_unit,
            worker_id=worker_id,
        )

    async def cancel_provider_work(self, run_id: str, generation: int, worker_id: str) -> bool:
        view = await self._store.status(run_id)
        if view.pool_kind != PoolKind.BATCH.value:
            return True
        return await self._batch.cancel_provider_batches(run_id, generation, worker_id)

    async def execute_job(
        self,
        run_id: str,
        generation: int,
        compiled: CompiledJob,
        pool: OnlinePool | BatchPool,
        *,
        continue_independent_work: bool,
        max_attempts: int,
        worker_id: str,
    ) -> None:
        request = compiled.request
        guard = None
        planning = (await self._store.status(run_id)).status is not RunStatus.WAITING
        if planning:
            await self._store.transition_run(
                run_id,
                RunStatus.PLANNING,
                expected_generation=generation,
            )
        provider_request = compiled.provider_request()
        expanding = isinstance(pool, OnlinePool) and request.output_token_expansion.enabled
        if provider_request is not None and (planning or expanding):
            preview = await _offload(pool.explain, provider_request)
            if isinstance(pool, OnlinePool) and pool.policy.max_estimated_cost is not None:
                guard = CostBudgetGuard.from_plan(preview.plan, pool.policy)
            if planning:
                await self._store.record_plan_cost(
                    run_id,
                    preview.plan,
                    forecast=preview.forecast,
                    expected_generation=generation,
                )
                await self._store.store_plan(
                    run_id,
                    preview.plan,
                    expected_generation=generation,
                )
        if planning:
            await self._store.transition_run(
                run_id,
                RunStatus.READY,
                expected_generation=generation,
            )
        await self._store.transition_run(
            run_id,
            RunStatus.RUNNING,
            expected_generation=generation,
        )
        parts = request.parts or (Part(id="result", content="", splittable=False),)
        job = OnlineJobAdvance(
            cost_budget_guard=guard,
            store=self._store,
            batch=self._batch,
            settle_failure=self._settle_failure,
            pool=pool,
            request=request,
            parts_by_id={part.id: part for part in parts},
            compiled=compiled,
            max_attempts=max_attempts,
        )
        context = await self._context_of(run_id, generation, worker_id)
        parallel_parts = compiled.max_parallel_parts
        if parallel_parts is None and isinstance(pool, OnlinePool):
            parallel_parts = sum(model.limits.max_parallel_requests for model in pool.models)
        completed = await self._coordinator.run(
            run_id,
            scheduling=DependencyScheduling(
                dependencies=compiled.dependencies,
                minimums=compiled.dependency_minimums,
                continue_independent_work=continue_independent_work,
                max_parallel=parallel_parts,
                generation=generation,
                acceptance_target=compiled.acceptance_target,
            ),
            adapter=job,
            context=context,
        )
        if completed:
            await self._finalize(run_id, generation)


def _is_cooling_exhaustion(error: BaseException) -> bool:
    if isinstance(error, ModelUnavailableError):
        return True
    if isinstance(error, RetryExhaustedError):
        return bool(error.failures) and all(
            isinstance(failure, ModelUnavailableError) for failure in error.failures
        )
    return False


def _cooling_retry_after(pool: OnlinePool | BatchPool) -> float | None:
    health = getattr(pool, "health", None)
    if health is None:
        return None
    deadlines = [
        max(after, 0.0)
        for model in pool.models
        if (after := health.status(model.name).retry_after_seconds) is not None
    ]
    return min(deadlines) if deadlines else None


def _with_dependency_outputs(
    part: Part,
    outputs: Mapping[str, str | None],
) -> Part:
    try:
        payload = json.loads(part.content)
    except json.JSONDecodeError:
        payload = {"input": part.content}
    if not isinstance(payload, dict):
        payload = {"input": payload}
    normalized: dict[str, Any] = dict(payload)
    normalized["dependency_outputs"] = dict(outputs)
    return Part(
        id=part.id,
        content=json.dumps(normalized, sort_keys=True),
        splittable=False,
        metadata=part.metadata,
    )
