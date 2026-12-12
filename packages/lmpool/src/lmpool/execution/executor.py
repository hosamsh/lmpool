from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Coroutine, Iterable, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import replace
from decimal import Decimal
from typing import Any

from lmpool.backends.base import (
    Backend,
    BackendError,
    BackendResult,
    StreamChunk,
    StreamEnd,
    StreamingBackend,
    SupportsTracePayload,
    create_usage,
)
from lmpool.contracts import AcceptedUnit, build_provider_call
from lmpool.errors import (
    CapacityTimeoutError,
    ConfigurationError,
    FailureKind,
    ModelUnavailableError,
    OutputTruncatedError,
    RejectedResultError,
    StreamInterruptedError,
    StructuredOutputError,
    UnsupportedBackendError,
)
from lmpool.execution.assembler import ResponseAssembler
from lmpool.execution.budget_guard import CostBudgetGuard, unit_baseline_cost
from lmpool.execution.cleanup import finish_cleanup
from lmpool.execution.expansion import (
    TRUNCATION_FINISH_REASONS,
    UnitExpansion,
    is_length_truncation,
)
from lmpool.execution.failures import classify_failure
from lmpool.execution.health import HealthDecision, HealthRegistry
from lmpool.execution.reducer import SimpleReducer, build_reduce_request
from lmpool.execution.retry import RetryExhaustedError, RetryPolicy, retry_with_failover
from lmpool.execution.run_loop import (
    CAPACITY_WAIT_WARNING_SECONDS,
    MIN_CAPACITY_WAIT_SECONDS,
    AcceptedObserver,
    BackfillLoop,
)
from lmpool.execution.tracing_guard import SafeJobTrace, SafeTraceRecorder
from lmpool.execution.units import (
    Assignment,
    Completed,
    ExecutableUnit,
    ExecutionError,
    ExecutionObserver,
    ResultValidator,
    WastedCall,
    call_context,
    cost_for,
    result_chunk_index,
    work_label,
)
from lmpool.logging import ContextLoggerAdapter, get_logger
from lmpool.model import CostBound, ModelSpec, PoolPolicy
from lmpool.planning.plan import ExecutionPlan, ModelAssignment, ReduceRequest, ReduceUnit, WorkUnit
from lmpool.request import CompletionRequest
from lmpool.response import CompletionResponse, Usage
from lmpool.scheduling.capacity import CapacityReservation, CapacityState
from lmpool.scheduling.scheduler import ScheduledAssignment, Scheduler
from lmpool.structured import (
    explain_structured_output_error,
    sanitize_finish_reason,
    structured_metadata_for_content,
)
from lmpool.tracing import JobTraceRecorder

__all__ = [
    "CAPACITY_WAIT_WARNING_SECONDS",
    "ExecutionError",
    "Executor",
    "ResultValidator",
]


class Executor:
    def __init__(
        self,
        *,
        models: Iterable[ModelSpec],
        backends: Mapping[str, Backend],
        scheduler: Scheduler,
        capacity_state: CapacityState,
        health: HealthRegistry,
        policy: PoolPolicy | None = None,
        retry_policy: RetryPolicy | None = None,
        reducer: SimpleReducer | None = None,
        capacity_timeout_seconds: float = 60.0,
        trace_recorder: JobTraceRecorder | None = None,
    ) -> None:
        self.models: tuple[ModelSpec, ...] = tuple(models)
        self.backends = dict(backends)
        self.scheduler = scheduler
        self.capacity_state = capacity_state
        self.policy = policy
        self.retry_policy = retry_policy or RetryPolicy()
        self.reducer = reducer or SimpleReducer()
        self.health = health
        self.capacity_timeout_seconds = capacity_timeout_seconds
        self.trace_recorder = trace_recorder
        self._safe_recorder = None if trace_recorder is None else SafeTraceRecorder(trace_recorder)
        self._assembler = ResponseAssembler(reducer=self.reducer)
        self._run_loop = BackfillLoop(scheduler=scheduler)
        self._model_by_name: dict[str, ModelSpec] = {
            name: model for model in self.models for name in _model_keys(model)
        }

    async def execute(
        self,
        request: CompletionRequest,
        plan: ExecutionPlan,
        *,
        validate_result: ResultValidator | None = None,
        on_accepted: AcceptedObserver | None = None,
        observer: ExecutionObserver | None = None,
        initial_completed: Sequence[AcceptedUnit] = (),
        max_attempts: int | None = None,
        cost_budget_guard: CostBudgetGuard | None = None,
    ) -> CompletionResponse:
        trace = await self._start_trace(request, plan)
        run_id = trace.job_id if trace is not None else uuid.uuid4().hex[:12]
        execution_logger = get_logger("execution", {"run_id": run_id})
        subrequest_limit = self._subrequest_limit()
        execution_logger.info(
            "lmpool.execution.started",
            extra={
                "part_count": len(request.parts),
                "work_units": len(plan.work_units),
                "reduce_units": len(plan.reduce_units),
            },
        )
        wasted: list[WastedCall] = []
        retry_policy = (
            self.retry_policy
            if max_attempts is None
            else replace(self.retry_policy, max_attempts=max_attempts)
        )
        global_semaphore = asyncio.Semaphore(max(1, subrequest_limit))
        if (
            cost_budget_guard is None
            and self.policy is not None
            and self.policy.max_estimated_cost is not None
        ):
            cost_budget_guard = CostBudgetGuard.from_plan(plan, self.policy)
        expansion_blocked = frozenset(unit.id for unit in plan.reduce_units if not unit.is_final)

        def run_unit(
            scheduled: ScheduledAssignment,
            completed_by_unit_id: Mapping[str, Completed],
        ) -> Coroutine[Any, Any, Completed]:
            return self._run_with_retry(
                self._build_executable(scheduled, completed_by_unit_id),
                request,
                global_semaphore,
                trace,
                execution_logger,
                validate_result,
                wasted,
                observer,
                retry_policy,
                cost_budget_guard=cost_budget_guard,
                expansion_blocked=expansion_blocked,
            )

        try:
            completed = await self._run_loop.run(
                plan=plan,
                subrequest_limit=subrequest_limit,
                run_unit=run_unit,
                capacity_timeout_seconds=self.capacity_timeout_seconds,
                trace=trace,
                execution_logger=execution_logger,
                on_accepted=on_accepted,
                initial_completed=self._restore_completed(initial_completed, plan),
            )
            if trace is not None:
                metadata: Mapping[str, Any] | None = trace.response_metadata()
            elif self._safe_recorder is not None:
                metadata = {"job_trace": {"degraded": True}}
            else:
                metadata = None
            response = self._assembler.build(
                request,
                plan,
                completed,
                wasted=wasted,
                metadata=metadata,
            )
            execution_logger.info(
                "lmpool.execution.succeeded",
                extra={
                    "part_count": len(request.parts),
                    "model_names": response.model_names,
                    "cost": str(response.cost),
                },
            )
            if trace is not None:
                await trace.finish_success(response)
            return response
        except BaseException as exc:
            execution_logger.exception(
                "lmpool.execution.failed",
                extra={
                    "part_count": len(request.parts),
                    "error_type": type(exc).__name__,
                },
            )
            if trace is not None:
                await trace.finish_error(exc)
            raise

    def _subrequest_limit(self) -> int:
        if self.policy is not None:
            return max(1, self.policy.max_parallel_subrequests)
        return max(1, sum(model.limits.max_parallel_requests for model in self.models))

    async def _start_trace(
        self,
        request: CompletionRequest,
        plan: ExecutionPlan,
    ) -> SafeJobTrace | None:
        if self._safe_recorder is None:
            return None
        return await self._safe_recorder.start_job(
            request=request,
            plan=plan,
            models=self.models,
            policy=self.policy,
        )

    def _build_executable(
        self,
        scheduled: ScheduledAssignment,
        completed_by_unit_id: Mapping[str, Completed],
    ) -> Assignment:
        work_unit = scheduled.work_unit
        executable_unit: ExecutableUnit
        if isinstance(work_unit, ReduceUnit):
            executable_unit = self._reduce_request(work_unit, completed_by_unit_id)
        else:
            executable_unit = work_unit
        return Assignment(
            work_unit=executable_unit,
            model_spec=scheduled.model_spec,
            assignment=scheduled.assignment,
            original=scheduled,
        )

    def _reduce_request(
        self,
        reduce_unit: ReduceUnit,
        completed_by_unit_id: Mapping[str, Completed],
    ) -> ReduceRequest:
        chunk_outputs: list[tuple[int | None, str]] = []
        for position, unit_id in enumerate(reduce_unit.chunk_unit_ids):
            result = completed_by_unit_id.get(unit_id)
            if result is None:
                raise ExecutionError(f"Reduce unit is missing completed chunk result: {unit_id!r}.")
            index = result_chunk_index(result)
            chunk_outputs.append((index if index is not None else position, result.result.content))
        return build_reduce_request(reduce_unit, chunk_outputs)

    async def _run_with_retry(
        self,
        assignment: Assignment,
        request: CompletionRequest,
        global_semaphore: asyncio.Semaphore,
        trace: SafeJobTrace | None,
        execution_logger: ContextLoggerAdapter,
        validate_result: ResultValidator | None = None,
        wasted: list[WastedCall] | None = None,
        observer: ExecutionObserver | None = None,
        retry_policy: RetryPolicy | None = None,
        *,
        cost_budget_guard: CostBudgetGuard | None = None,
        expansion_blocked: frozenset[str] = frozenset(),
    ) -> Completed:
        active_retry_policy = retry_policy or self.retry_policy
        candidates = self._failover_candidates(
            assignment,
            allow_failover=active_retry_policy.allow_failover,
        )
        expansion = self._unit_expansion(assignment, request, cost_budget_guard, expansion_blocked)
        current = assignment
        expansions_used = 0

        async def call(candidate: Assignment, attempt: int) -> Completed:
            nonlocal current, expansions_used
            if attempt == 1:
                current = candidate
                expansions_used = 0
                if expansion is not None and expansion.last_truncation is not None:
                    resized = expansion.grow(candidate)
                    if resized is None:
                        raise expansion.last_truncation
                    current = resized
            while True:
                if expansion is not None and expansion.last_truncation is not None:
                    if not expansion.reserve(current):
                        raise expansion.last_truncation
                try:
                    return await self._run_candidate(
                        current,
                        request,
                        global_semaphore,
                        attempt + expansions_used,
                        trace,
                        execution_logger,
                        validate_result,
                        wasted,
                        observer,
                        expansion=expansion,
                    )
                except BackendError as error:
                    if expansion is None or not is_length_truncation(error):
                        raise
                    expansion.last_truncation = error
                    expansion.truncated_output_tokens = current.assignment.estimated_output_tokens
                    if expansions_used >= expansion.policy.max_expansions:
                        raise
                    resized = expansion.grow(current)
                    if resized is None:
                        raise
                    current = resized
                    expansions_used += 1

        try:
            return await retry_with_failover(
                candidates,
                call,
                policy=active_retry_policy,
                operation_name=f"work unit {work_label(assignment.work_unit)}",
            )
        except RetryExhaustedError as exc:
            execution_logger.warning(
                "lmpool.retry.exhausted",
                extra={
                    **call_context(assignment, assignment.model_spec.name, 0),
                    "candidate_count": len(candidates),
                    "failure_types": tuple(type(failure).__name__ for failure in exc.failures),
                },
            )
            for failure_type in (
                OutputTruncatedError,
                UnsupportedBackendError,
                CapacityTimeoutError,
                RejectedResultError,
                StreamInterruptedError,
                StructuredOutputError,
            ):
                if exc.failures and all(
                    isinstance(failure, failure_type) for failure in exc.failures
                ):
                    raise exc.failures[0] from exc
            raise

    def _unit_expansion(
        self,
        assignment: Assignment,
        request: CompletionRequest,
        guard: CostBudgetGuard | None,
        blocked: frozenset[str],
    ) -> UnitExpansion | None:
        policy = request.output_token_expansion
        work_unit = assignment.work_unit
        if not policy.enabled or work_unit.kind == "chunk" or work_unit.id in blocked:
            return None
        cost_bound = self.policy.cost_bound if self.policy is not None else CostBound.PESSIMISTIC
        candidates = work_unit.candidate_assignments or (assignment.assignment,)
        return UnitExpansion(
            policy=policy,
            unit_key=(work_unit.part_id, work_unit.id),
            unit_baseline=unit_baseline_cost(candidates, cost_bound),
            guard=guard,
        )

    def _failover_candidates(
        self, assignment: Assignment, *, allow_failover: bool
    ) -> list[Assignment]:
        candidates = [assignment]
        if not allow_failover:
            return candidates
        planned_candidates = self._planned_candidate_assignments(assignment.work_unit)
        if not planned_candidates:
            return candidates
        seen = {assignment.model_spec.name}
        for model_name, planned_assignment in planned_candidates.items():
            model = self._model_by_name.get(model_name)
            if model is None:
                continue
            name = model.name
            if name in seen:
                continue
            if not self.health.is_available(name):
                continue
            if model.provider not in self.backends and name not in self.backends:
                continue
            candidates.append(
                Assignment(
                    work_unit=assignment.work_unit,
                    model_spec=model,
                    assignment=planned_assignment,
                    original=None,
                )
            )
            seen.add(name)
        return candidates

    @staticmethod
    def _planned_candidate_assignments(work_unit: ExecutableUnit) -> dict[str, ModelAssignment]:
        candidates: dict[str, ModelAssignment] = {}
        for candidate in work_unit.candidate_assignments:
            candidates.setdefault(candidate.model_name, candidate)
        return candidates

    async def _run_candidate(
        self,
        assignment: Assignment,
        request: CompletionRequest,
        global_semaphore: asyncio.Semaphore,
        attempt: int,
        trace: SafeJobTrace | None,
        execution_logger: ContextLoggerAdapter,
        validate_result: ResultValidator | None = None,
        wasted: list[WastedCall] | None = None,
        observer: ExecutionObserver | None = None,
        *,
        expansion: UnitExpansion | None = None,
    ) -> Completed:
        started = time.perf_counter()
        model_pool_name = assignment.model_spec.name
        context = call_context(assignment, model_pool_name, attempt)
        execution_logger.info("lmpool.call.started", extra=context)
        if observer is not None:
            await observer.attempt_started(assignment, attempt)

        from_scheduler = attempt == 1 and assignment.original is not None
        scheduler_reservation_pending = from_scheduler
        provider_payload: Mapping[str, Any] | None = None

        async def record_failure(
            error: BaseException,
            *,
            usage: Usage | None = None,
            finish_reason: str | None = None,
            reasoning_tokens: int | None = None,
        ) -> None:
            await self._record_call_failure(
                assignment=assignment,
                attempt=attempt,
                provider_payload=provider_payload,
                error=error,
                started=started,
                trace=trace,
                execution_logger=execution_logger,
                context=context,
                usage=usage,
            )
            if observer is not None:
                await observer.attempt_failed(
                    assignment,
                    attempt,
                    error,
                    usage,
                    finish_reason=finish_reason,
                    reasoning_tokens=reasoning_tokens,
                )

        try:
            try:
                backend = self._backend_for(assignment.model_spec)
            except UnsupportedBackendError as error:
                await record_failure(error)
                raise
            if trace is not None:
                provider_payload = _provider_payload_for(backend, assignment, request)
                await trace.record_call_started(
                    assignment=assignment,
                    attempt=attempt,
                    provider_payload=provider_payload,
                )

            async with AsyncExitStack() as stack:
                try:
                    await _acquire(global_semaphore, self.capacity_timeout_seconds)
                    stack.callback(global_semaphore.release)
                except CapacityTimeoutError as error:
                    await record_failure(error)
                    raise

                admission = self.health.try_admit(model_pool_name)
                if not admission.allowed:
                    error = ModelUnavailableError(
                        f"Model {model_pool_name!r} is unavailable "
                        "(cooling down, or a recovery probe is in flight)."
                    )
                    await self._record_call_failure(
                        assignment=assignment,
                        attempt=attempt,
                        provider_payload=provider_payload,
                        error=error,
                        started=started,
                        trace=trace,
                        execution_logger=execution_logger,
                        context=context,
                    )
                    if observer is not None:
                        await observer.attempt_deferred(assignment, attempt)
                    raise error
                if admission.probe:
                    stack.callback(self.health.release_probe, model_pool_name)

                if from_scheduler:
                    assert assignment.original is not None
                    reservation: CapacityReservation | None = assignment.original.reservation
                else:
                    reservation = await self._reserve_with_wait(assignment.assignment)
                if reservation is None:
                    error = CapacityTimeoutError("Timed out waiting for execution capacity.")
                    await record_failure(error)
                    raise error

                scheduler_reservation_pending = False
                result_usage: Usage | None = None
                result: BackendResult | None = None
                try:
                    result = await self._backend_complete(assignment, request, backend)
                    result_usage = result.usage
                    if request.response_format is not None or validate_result is not None:
                        await asyncio.to_thread(
                            self._accept_or_raise,
                            request,
                            assignment,
                            result,
                            validate_result,
                        )
                    if (
                        expansion is not None
                        and request.response_format is None
                        and result.finish_reason in TRUNCATION_FINISH_REASONS
                    ):
                        raise OutputTruncatedError(
                            f"model {model_pool_name!r} stopped at max_output_tokens "
                            f"({result.usage.output_tokens}/"
                            f"{assignment.assignment.estimated_output_tokens}).",
                            usage=result.usage,
                            finish_reason=result.finish_reason,
                            reasoning_tokens=result.reasoning_tokens,
                        )
                except BackendError as exc:
                    if isinstance(exc, StreamInterruptedError):
                        result_usage = exc.usage or Usage(
                            input_tokens=assignment.assignment.estimated_input_tokens,
                            output_tokens=assignment.assignment.estimated_output_tokens,
                        )
                    elif result_usage is None and exc.usage is not None:
                        result_usage = exc.usage
                    exc.usage = result_usage
                    if result is not None:
                        exc.finish_reason = result.finish_reason
                        exc.reasoning_tokens = result.reasoning_tokens
                    if not is_length_truncation(exc):
                        decision = self.health.record_failure(
                            model_pool_name,
                            classify_failure(exc),
                            retry_after=exc.retry_after,
                        )
                        await self._record_health_decision(trace, decision)
                    if result_usage is not None:
                        if wasted is not None:
                            wasted.append(
                                WastedCall(
                                    part_id=assignment.work_unit.part_id,
                                    model_spec=assignment.model_spec,
                                    usage=result_usage,
                                )
                            )
                        if expansion is not None:
                            expansion.wasted_cost += cost_for(assignment.model_spec, result_usage)
                    await record_failure(
                        exc,
                        usage=result_usage,
                        finish_reason=exc.finish_reason,
                        reasoning_tokens=exc.reasoning_tokens,
                    )
                    raise
                finally:
                    await finish_cleanup(
                        self._release(assignment, reservation, from_scheduler, usage=result_usage)
                    )

                duration_seconds = time.perf_counter() - started
                self.health.record_success(model_pool_name)
                await self._record_latency(assignment, result.latency)
                if trace is not None:
                    await trace.record_call_succeeded(
                        assignment=assignment,
                        attempt=attempt,
                        provider_payload=provider_payload,
                        result=result,
                        duration_seconds=duration_seconds,
                        cost=cost_for(assignment.model_spec, result.usage),
                    )
                execution_logger.info(
                    "lmpool.call.succeeded",
                    extra={
                        **context,
                        "duration_seconds": duration_seconds,
                        "input_tokens": result.usage.input_tokens,
                        "output_tokens": result.usage.output_tokens,
                        "cached_input_tokens": result.usage.cached_input_tokens,
                        "cache_write_input_tokens": result.usage.cache_write_input_tokens,
                    },
                )
                if observer is not None:
                    await observer.attempt_succeeded(assignment, attempt, result)
                return Completed(assignment=assignment, result=result)
        except BaseException:
            if scheduler_reservation_pending and assignment.original is not None:
                await finish_cleanup(self.scheduler.cancel(assignment.original))
            raise
        raise ExecutionError("unreachable: _run_candidate exited without result")

    async def _reserve_with_wait(self, planned: ModelAssignment) -> CapacityReservation | None:
        deadline = time.monotonic() + self.capacity_timeout_seconds
        while True:
            reservation = await self.capacity_state.reserve(planned)
            if reservation is not None:
                return reservation
            capacity = self.capacity_state.capacities.get(planned.model_name)
            if capacity is None:
                return None
            check = await capacity.check(tokens=planned.total_reserved_tokens)
            if not check.can_eventually_fit:
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            wait = check.wait_seconds if check.wait_seconds is not None else 0.0
            await asyncio.sleep(min(max(wait, MIN_CAPACITY_WAIT_SECONDS), remaining))

    def _restore_completed(
        self, units: Sequence[AcceptedUnit], plan: ExecutionPlan
    ) -> tuple[Completed, ...]:
        if not units:
            return ()
        planned = {item.id: item for item in (*plan.work_units, *plan.reduce_units)}
        candidates_by_unit: dict[str, list[ModelAssignment]] = {}
        for assignment in plan.assignments:
            candidates_by_unit.setdefault(assignment.unit_id, []).append(assignment)
        return tuple(self._rebuild_completed(unit, planned, candidates_by_unit) for unit in units)

    def _rebuild_completed(
        self,
        unit: AcceptedUnit,
        planned: Mapping[str, WorkUnit | ReduceUnit],
        candidates_by_unit: Mapping[str, Sequence[ModelAssignment]],
    ) -> Completed:
        work_unit = planned.get(unit.unit_id)
        if work_unit is None:
            raise ConfigurationError(
                f"Checkpoint {unit.unit_id!r} is not part of the execution plan"
            )
        executable = (
            ReduceRequest(
                id=work_unit.id,
                part_id=work_unit.part_id,
                messages=work_unit.messages,
                content="",
                input_tokens=work_unit.input_tokens,
                requested_output_tokens=work_unit.requested_output_tokens,
                candidate_assignments=work_unit.candidate_assignments,
            )
            if isinstance(work_unit, ReduceUnit)
            else work_unit
        )
        candidates = candidates_by_unit.get(unit.unit_id, ())
        assignment = next(
            (item for item in candidates if item.model_name == unit.model_name),
            candidates[0] if candidates else None,
        )
        if assignment is None:
            raise ConfigurationError(f"Checkpoint {unit.unit_id!r} has no planned assignment")
        model = self._model_by_name[assignment.model_name]
        return Completed(
            assignment=Assignment(
                work_unit=executable,
                model_spec=model,
                assignment=assignment,
            ),
            result=BackendResult(
                content=unit.content,
                usage=unit.usage,
                model_name=unit.provider_model or model.model,
                latency=0,
                raw_metadata={**unit.metadata, "restored_checkpoint": True},
            ),
            checkpoint=unit,
        )

    async def _backend_complete(
        self,
        assignment: Assignment,
        request: CompletionRequest,
        backend: Backend,
    ) -> BackendResult:
        if request.preferences.stream_transport and isinstance(backend, StreamingBackend):
            return await self._backend_stream(assignment, request, backend)

        timeout_seconds = request.preferences.timeout_seconds
        call = build_provider_call(assignment.work_unit, assignment.model_spec, request)
        try:
            if timeout_seconds is None:
                return await backend.complete(call)
            try:
                async with asyncio.timeout(timeout_seconds):
                    return await backend.complete(call)
            except TimeoutError as exc:
                raise BackendError(
                    f"Backend call exceeded the per-request timeout of {timeout_seconds} seconds.",
                    classification=FailureKind.TRANSIENT,
                ) from exc
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(
                f"Backend raised {type(exc).__name__} for model "
                f"{assignment.model_spec.name!r}: {exc}",
                classification=FailureKind.TRANSIENT,
            ) from exc

    async def _backend_stream(
        self,
        assignment: Assignment,
        request: CompletionRequest,
        backend: StreamingBackend,
    ) -> BackendResult:
        started = time.perf_counter()
        stream = backend.stream(
            build_provider_call(assignment.work_unit, assignment.model_spec, request)
        )
        preferences = request.preferences
        total_timeout = preferences.timeout_seconds
        first_chunk_timeout = preferences.first_chunk_timeout_seconds
        total_deadline = time.monotonic() + total_timeout if total_timeout is not None else None
        first_chunk_deadline = (
            time.monotonic() + first_chunk_timeout if first_chunk_timeout is not None else None
        )

        chunks: list[str] = []
        committed = False
        result_usage: Usage | None = None
        model_name: str | None = None
        finish_reason: str | None = None
        reasoning_tokens: int | None = None
        end_metadata: Mapping[str, Any] = {}
        try:
            while True:
                try:
                    event = await asyncio.wait_for(
                        anext(stream),
                        timeout=self._stream_phase_timeout(
                            total_deadline, None if committed else first_chunk_deadline
                        ),
                    )
                except StopAsyncIteration:
                    break
                except TimeoutError as exc:
                    raise self._stream_timeout_error(
                        assignment,
                        committed,
                        chunks,
                        result_usage,
                        total_timeout,
                        first_chunk_timeout,
                    ) from exc
                except Exception as exc:
                    raise self._stream_failure_error(
                        assignment, committed, chunks, result_usage, exc
                    ) from exc
                if isinstance(event, StreamChunk):
                    chunks.append(event.text)
                    committed = True
                elif isinstance(event, StreamEnd):
                    result_usage = event.usage
                    model_name = event.model_name
                    finish_reason = sanitize_finish_reason(event.finish_reason)
                    reasoning_tokens = event.reasoning_tokens
                    end_metadata = dict(event.raw_metadata)
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                with suppress(Exception):
                    await aclose()

        if finish_reason == "content_filter":
            raise StreamInterruptedError(
                "provider filtered the streamed response (finish_reason=content_filter)",
                partial_content="".join(chunks),
                usage=result_usage,
                classification=FailureKind.REJECTED,
                finish_reason=finish_reason,
                reasoning_tokens=reasoning_tokens,
            )
        return BackendResult(
            content="".join(chunks),
            usage=result_usage if result_usage is not None else create_usage(),
            model_name=model_name if model_name is not None else assignment.model_spec.name,
            latency=time.perf_counter() - started,
            raw_metadata={
                **end_metadata,
                "stream": {
                    "chunk_count": len(chunks),
                    "finish_reason": finish_reason,
                },
            },
            finish_reason=finish_reason,
            reasoning_tokens=reasoning_tokens,
        )

    @staticmethod
    def _stream_phase_timeout(
        total_deadline: float | None,
        first_chunk_deadline: float | None,
    ) -> float | None:
        deadlines = [
            deadline for deadline in (total_deadline, first_chunk_deadline) if deadline is not None
        ]
        if not deadlines:
            return None
        return max(min(deadlines) - time.monotonic(), 0.0)

    @staticmethod
    def _stream_timeout_error(
        assignment: Assignment,
        committed: bool,
        chunks: list[str],
        result_usage: Usage | None,
        total_timeout: float | None,
        first_chunk_timeout: float | None,
    ) -> Exception:
        if committed:
            return StreamInterruptedError(
                f"Streamed call exceeded the total timeout of {total_timeout} seconds "
                f"after {len(chunks)} chunk(s).",
                partial_content="".join(chunks),
                usage=result_usage,
            )
        return BackendError(
            f"Streamed call produced no first chunk for model "
            f"{assignment.model_spec.name!r} within "
            f"{first_chunk_timeout if first_chunk_timeout is not None else total_timeout} seconds.",
            classification=FailureKind.TRANSIENT,
        )

    @staticmethod
    def _stream_failure_error(
        assignment: Assignment,
        committed: bool,
        chunks: list[str],
        result_usage: Usage | None,
        exc: Exception,
    ) -> Exception:
        if not committed:
            if isinstance(exc, BackendError):
                return exc
            return BackendError(
                f"Backend stream failed before the first chunk for model "
                f"{assignment.model_spec.name!r}: {exc}",
                classification=FailureKind.TRANSIENT,
            )
        classification = (
            classify_failure(exc) if isinstance(exc, BackendError) else FailureKind.STRUCTURAL
        )
        return StreamInterruptedError(
            f"Streamed call for model {assignment.model_spec.name!r} broke after "
            f"{len(chunks)} chunk(s): {exc}",
            partial_content="".join(chunks),
            usage=exc.usage
            if isinstance(exc, BackendError) and exc.usage is not None
            else result_usage,
            classification=classification,
            finish_reason=exc.finish_reason if isinstance(exc, BackendError) else None,
            reasoning_tokens=exc.reasoning_tokens if isinstance(exc, BackendError) else None,
        )

    def _accept_or_raise(
        self,
        request: CompletionRequest,
        assignment: Assignment,
        result: BackendResult,
        validate_result: ResultValidator | None,
    ) -> None:
        work_unit = assignment.work_unit
        content = result.content
        if request.response_format is not None:
            try:
                structured_metadata_for_content(content, request.response_format)
            except StructuredOutputError as exc:
                enriched = explain_structured_output_error(
                    exc,
                    content=content,
                    model_name=result.model_name or assignment.model_spec.model,
                    raw_metadata=result.raw_metadata,
                    output_tokens=result.usage.output_tokens,
                    max_output_tokens=assignment.assignment.estimated_output_tokens,
                    finish_reason=result.finish_reason,
                    reasoning_tokens=result.reasoning_tokens,
                )
                if enriched is not exc:
                    raise enriched from None
                raise
        if validate_result is not None:
            reason = validate_result(work_unit.part_id, content)
            if reason:
                raise RejectedResultError(
                    reason,
                    finish_reason=result.finish_reason,
                    reasoning_tokens=result.reasoning_tokens,
                )

    def _backend_for(self, model_spec: ModelSpec) -> Backend:
        backend = self.backends.get(model_spec.name) or self.backends.get(model_spec.provider)
        if backend is None:
            raise UnsupportedBackendError(
                f"Unsupported provider {model_spec.provider!r} for model {model_spec.name!r}."
            )
        return backend

    async def _release(
        self,
        assignment: Assignment,
        reservation: CapacityReservation,
        from_scheduler: bool,
        *,
        usage: Usage | None,
    ) -> None:
        if from_scheduler and assignment.original is not None:
            actual_tokens = (
                reservation.reserved_tokens
                if usage is None
                else usage.input_tokens + usage.output_tokens
            )
            await self.scheduler.release(assignment.original, actual_tokens=actual_tokens)
        else:
            await self.capacity_state.release(reservation, usage=usage)

    async def _record_latency(self, assignment: Assignment, latency: float | None) -> None:
        capacity = self.capacity_state.capacities.get(assignment.model_spec.name)
        if capacity is not None:
            await capacity.record_latency(latency)

    async def _record_health_decision(
        self,
        trace: SafeJobTrace | None,
        decision: HealthDecision,
    ) -> None:
        if decision.action == "noop" or trace is None:
            return
        await trace.record_health_event(
            {
                "model_name": decision.model_name,
                "kind": decision.kind.value,
                "action": decision.action,
                "cooldown_seconds": decision.cooldown_seconds,
                "trips": decision.trips,
                "reason": decision.reason,
            }
        )

    async def _record_call_failure(
        self,
        *,
        assignment: Assignment,
        attempt: int,
        provider_payload: Mapping[str, Any] | None,
        error: BaseException,
        started: float,
        trace: SafeJobTrace | None,
        execution_logger: ContextLoggerAdapter,
        context: Mapping[str, object],
        usage: Usage | None = None,
    ) -> None:
        duration_seconds = time.perf_counter() - started
        wasted_cost = cost_for(assignment.model_spec, usage) if usage is not None else Decimal("0")
        if trace is not None:
            await trace.record_call_failed(
                assignment=assignment,
                attempt=attempt,
                provider_payload=provider_payload,
                error=error,
                duration_seconds=duration_seconds,
            )
        execution_logger.warning(
            "lmpool.call.failed",
            extra={
                **context,
                "error_type": type(error).__name__,
                "duration_seconds": duration_seconds,
                "input_tokens": usage.input_tokens if usage is not None else 0,
                "output_tokens": usage.output_tokens if usage is not None else 0,
                "wasted_cost": str(wasted_cost),
            },
        )


async def _acquire(semaphore: asyncio.Semaphore, timeout: float) -> None:
    acquire = asyncio.ensure_future(semaphore.acquire())
    try:
        await asyncio.wait_for(asyncio.shield(acquire), timeout=timeout)
    except (TimeoutError, asyncio.CancelledError) as exc:
        acquire.cancel()
        with suppress(asyncio.CancelledError):
            await acquire
        if not acquire.cancelled():
            semaphore.release()
        if isinstance(exc, TimeoutError):
            raise CapacityTimeoutError("Timed out waiting for execution capacity.") from exc
        raise


def _provider_payload_for(
    backend: Backend,
    assignment: Assignment,
    request: CompletionRequest,
) -> Mapping[str, Any] | None:
    if not isinstance(backend, SupportsTracePayload):
        return None
    try:
        return backend.trace_payload(
            build_provider_call(assignment.work_unit, assignment.model_spec, request)
        )
    except Exception as exc:
        return {
            "normalization_error": {
                "type": type(exc).__name__,
                "message": str(exc),
            }
        }


def _model_keys(model: ModelSpec) -> tuple[str, ...]:
    return tuple(dict.fromkeys((model.name, model.model)))
