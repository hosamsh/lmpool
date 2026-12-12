from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

from lmpool.batch.models import ProviderBatchRef
from lmpool.batch.protocol import BatchBackend, BatchItem, BatchProviderError
from lmpool.contracts import build_provider_call
from lmpool.errors import (
    STRUCTURAL_STATUS_CODES,
    BackendError,
    BatchPoolMismatchError,
    BatchRefreshError,
    BatchResultError,
    BatchSubmissionError,
    FailureKind,
    StructuredOutputError,
)
from lmpool.execution.reducer import build_reduce_request
from lmpool.execution.units import ResultValidator
from lmpool.logging import get_logger
from lmpool.model import ModelSpec
from lmpool.planning.plan import ExecutionPlan, ReduceRequest, ReduceUnit, WorkUnit
from lmpool.request import CompletionRequest
from lmpool.runtime import QuotaKey
from lmpool.serialization import canonical_hash
from lmpool.structured import structured_metadata_for_content
from lmpool.telemetry import sanitize_response_metadata

from lmpool_batch import planning
from lmpool_batch.assembly import assemble_response
from lmpool_batch.models import (
    AcceptedBatchResult,
    BatchAttempt,
    BatchJobSnapshot,
    BatchJobStatus,
    BatchUnitState,
)
from lmpool_batch.planning import (
    _batch_cost,
    _custom_id,
    _shard,
    plan_dict,
    pool_fingerprint,
    request_from_dict,
)

logger = get_logger("batch")

_GONE_STATUS_CODES = frozenset({404, 410})

ModelOf = Callable[[str], ModelSpec]
BackendOf = Callable[[str], BatchBackend]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _provider_status_code(error: BaseException) -> int | None:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status_code = getattr(current, "status_code", None)
        if isinstance(status_code, int):
            return status_code
        current = current.__cause__ or current.__context__
    return None


def _structural_provider_error(error: BaseException) -> bool:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, BackendError):
            if current.classification is FailureKind.STRUCTURAL:
                return True
            if current.classification is FailureKind.TRANSIENT:
                return False
        status_code = getattr(current, "status_code", None)
        if isinstance(status_code, int):
            if status_code in STRUCTURAL_STATUS_CODES:
                return True
            if status_code == 429 or status_code >= 500:
                return False
        current = current.__cause__ or current.__context__
    return False


def _provider_says_gone(error: BaseException) -> bool:
    return _provider_status_code(error) in _GONE_STATUS_CODES


def _gone_provider_ref(ref: ProviderBatchRef, error: BaseException) -> ProviderBatchRef:
    status_code = _provider_status_code(error)
    verdict = type(error).__name__
    if isinstance(status_code, int):
        verdict = f"{verdict}:{status_code}"
    return replace(
        ref,
        status="failed",
        raw_status=f"terminal_error:{verdict}",
        completed_at=utc_now(),
        last_refreshed_at=utc_now(),
        extra={**ref.extra, "terminal_error": str(error)},
    )


def _record_observation_error(ref: ProviderBatchRef, error: BaseException) -> ProviderBatchRef:
    status_code = _provider_status_code(error)
    signature = f"{type(error).__name__}:{status_code}"
    previous = str(ref.extra.get("observation_error_signature", ""))
    previous_count = int(ref.extra.get("observation_error_count", 0))
    count = previous_count + 1 if previous == signature else 1
    return replace(
        ref,
        extra={
            **ref.extra,
            "observation_error": str(error),
            "observation_error_count": count,
            "observation_error_signature": signature,
        },
        last_refreshed_at=utc_now(),
    )


def _clear_observation_error(ref: ProviderBatchRef) -> ProviderBatchRef:
    if "observation_error_count" not in ref.extra:
        return ref
    extra = dict(ref.extra)
    for key in (
        "observation_error",
        "observation_error_count",
        "observation_error_signature",
    ):
        extra.pop(key, None)
    return replace(ref, extra=extra)


def _retry(unit: BatchUnitState, reason: str) -> BatchUnitState:
    status = "retryable" if unit.next_candidate < len(unit.candidate_models) else "exhausted"
    return replace(unit, status=cast(Any, status), last_error=reason)


def _unit_part_id(unit_id: str, request: CompletionRequest) -> str | None:
    for part in request.parts:
        if unit_id == f"part:{part.id}" or unit_id.startswith(f"part:{part.id}:"):
            return part.id
    return None


async def _return(value: ProviderBatchRef) -> ProviderBatchRef:
    return value


def _validated_plan(
    pool: Any, snapshot: BatchJobSnapshot, model_of: ModelOf
) -> tuple[CompletionRequest, ExecutionPlan]:
    if snapshot.pool_fingerprint != pool_fingerprint(pool.models, pool.policy):
        raise BatchPoolMismatchError(
            "batch snapshot does not match this pool configuration",
            snapshot=snapshot,
        )
    request = request_from_dict(snapshot.request)
    selected = tuple(model_of(name) for name in snapshot.selected_models)
    plan = planning.make_plan(selected, pool.policy, request, pool.estimator, pool.planner.planning)
    if canonical_hash(plan_dict(plan)) != snapshot.plan_fingerprint:
        raise BatchPoolMismatchError("batch plan fingerprint changed", snapshot=snapshot)
    return request, plan


async def _observe_ref(
    old: ProviderBatchRef,
    outcome: ProviderBatchRef | BaseException,
    model_of: ModelOf,
    backend_of: BackendOf,
    max_structural_failures: int,
) -> tuple[ProviderBatchRef, BatchRefreshError | None]:
    if isinstance(outcome, asyncio.CancelledError):
        raise outcome
    if not isinstance(outcome, BaseException):
        return _clear_observation_error(outcome), None
    if _provider_says_gone(outcome):
        return _gone_provider_ref(old, outcome), None
    if not _structural_provider_error(outcome):
        return old, BatchRefreshError(f"provider refresh failed: {outcome}")
    ref = _record_observation_error(old, outcome)
    count = int(ref.extra.get("observation_error_count", 0))
    if count < max_structural_failures:
        return ref, BatchRefreshError(f"provider refresh failed: {outcome}")
    try:
        ref = await backend_of(ref.pool_model_name).cancel(ref, model_of(ref.pool_model_name))
    except Exception as cancel_error:
        if _provider_says_gone(cancel_error):
            return _gone_provider_ref(ref, cancel_error), None
        return ref, BatchRefreshError(
            f"provider observation and cancellation failed: {cancel_error}"
        )
    return ref, None


async def _settle_ref(
    backend_of: BackendOf,
    model_of: ModelOf,
    validator: ResultValidator | None,
    snapshot: BatchJobSnapshot,
    ref: ProviderBatchRef,
    units: dict[str, BatchUnitState],
    request: CompletionRequest,
) -> BatchRefreshError | BatchResultError | None:
    if ref.status in {"completed", "expired"}:
        try:
            await _collect(
                backend_of,
                model_of,
                validator,
                snapshot,
                ref,
                units,
                request,
                allow_missing=ref.status == "expired",
            )
        except (BatchRefreshError, BatchResultError) as error:
            return error
        if ref.status == "expired":
            _fail_ref(ref, units, "provider batch expired")
    elif ref.status in {"failed", "cancelled"}:
        _fail_ref(ref, units, f"provider batch {ref.status}")
    return None


def _job_status(
    cancellation_requested: bool,
    units: Mapping[str, BatchUnitState],
    refs: Sequence[ProviderBatchRef],
) -> BatchJobStatus:
    all_terminal = all(ref.terminal for ref in refs)
    if cancellation_requested:
        return "cancelled" if all_terminal else "cancelling"
    if all_terminal:
        if all(unit.status == "accepted" for unit in units.values()):
            return "completed"
        if any(unit.status == "exhausted" for unit in units.values()):
            return "failed"
    return "running"


async def reconcile(
    *,
    pool: Any,
    validator: ResultValidator | None,
    snapshot: BatchJobSnapshot,
    model_of: ModelOf,
    backend_of: BackendOf,
) -> BatchJobSnapshot:
    request, plan = await asyncio.to_thread(_validated_plan, pool, snapshot, model_of)
    units = {item.unit_id: item for item in snapshot.units}
    refs: list[ProviderBatchRef] = []
    refreshed = await asyncio.gather(
        *(
            backend_of(ref.pool_model_name).refresh(ref, model_of(ref.pool_model_name))
            if not ref.terminal
            else _return(ref)
            for ref in snapshot.provider_batches
        ),
        return_exceptions=True,
    )
    reconcile_error: BatchRefreshError | BatchResultError | BatchSubmissionError | None = None
    for old, outcome in zip(snapshot.provider_batches, refreshed, strict=True):
        ref, observation_error = await _observe_ref(
            old, outcome, model_of, backend_of, snapshot.execution.max_structural_failures
        )
        reconcile_error = reconcile_error or observation_error
        refs.append(ref)
        result_error = await _settle_ref(
            backend_of, model_of, validator, snapshot, ref, units, request
        )
        reconcile_error = reconcile_error or result_error
    if snapshot.cancellation_requested:
        for key, unit in units.items():
            if unit.status in {"pending", "retryable"}:
                units[key] = replace(unit, status="cancelled")
    else:
        submitted_refs, submission_error = await _submit_ready(
            snapshot, plan, units, request, model_of, backend_of
        )
        refs.extend(submitted_refs)
        reconcile_error = reconcile_error or submission_error
    status = _job_status(snapshot.cancellation_requested, units, refs)
    response = snapshot.response
    terminal_at = snapshot.terminal_at
    if status == "completed":
        response = assemble_response(
            model_of=model_of, request=request, plan=plan, units=units, job_id=snapshot.id
        )
    if status in {"completed", "failed", "cancelled"}:
        terminal_at = utc_now()
    reconciled = replace(
        snapshot,
        units=tuple(units[item.unit_id] for item in snapshot.units),
        provider_batches=tuple(refs),
        status=status,
        response=response,
        updated_at=utc_now(),
        terminal_at=terminal_at,
    )
    if reconcile_error is not None:
        error_type = type(reconcile_error)
        raise error_type(str(reconcile_error), snapshot=reconciled) from reconcile_error
    logger.info(
        "lmpool.batch.refreshed",
        extra={
            "job_id": reconciled.id,
            "status": status,
            "provider_batches": len(refs),
            "accepted_units": sum(item.status == "accepted" for item in units.values()),
        },
    )
    return reconciled


async def _collect(
    backend_of: BackendOf,
    model_of: ModelOf,
    validator: ResultValidator | None,
    snapshot: BatchJobSnapshot,
    ref: ProviderBatchRef,
    units: dict[str, BatchUnitState],
    request: CompletionRequest,
    *,
    allow_missing: bool = False,
) -> None:
    associated = {
        attempt.custom_id: unit
        for unit in units.values()
        for attempt in unit.attempts
        if attempt.custom_id in ref.custom_ids and attempt.submission_key == ref.submission_key
    }
    pending = {
        custom_id: unit
        for custom_id, unit in associated.items()
        if any(
            attempt.custom_id == custom_id and attempt.status == "submitted"
            for attempt in unit.attempts
        )
    }
    if not pending:
        return
    try:
        results = await backend_of(ref.pool_model_name).results(ref, model_of(ref.pool_model_name))
    except Exception as exc:
        raise BatchRefreshError(
            f"batch result collection failed: {exc}", snapshot=snapshot
        ) from exc
    ids = [item.custom_id for item in (*results.successes, *results.errors)]
    duplicates = {key for key, count in Counter(ids).items() if count > 1}
    anomalies: list[str] = []
    if duplicates:
        anomalies.append("provider returned duplicate custom_id values")
    unknown = set(ids).difference(associated)
    if unknown:
        anomalies.append("provider returned unknown custom_id values")
    missing = set(pending).difference(ids)
    if missing and not allow_missing:
        anomalies.append("provider omitted custom_id values")
    for result in results.successes:
        if result.custom_id not in pending or result.custom_id in duplicates:
            continue
        unit = pending[result.custom_id]
        model = model_of(ref.pool_model_name)
        cost = _batch_cost(model, result.usage)
        rejection: str | None = None
        try:
            if request.response_format is not None:
                await asyncio.to_thread(
                    structured_metadata_for_content, result.content, request.response_format
                )
            if validator is not None:
                rejection = await asyncio.to_thread(
                    validator, _unit_part_id(unit.unit_id, request), result.content
                )
        except StructuredOutputError as exc:
            rejection = str(exc)
        attempt = next(item for item in unit.attempts if item.custom_id == result.custom_id)
        updated_attempt = replace(
            attempt,
            status="rejected" if rejection else "accepted",
            usage=result.usage,
            finish_reason=result.finish_reason,
            reasoning_tokens=result.reasoning_tokens,
            cost=cost,
            error=rejection,
        )
        attempts = tuple(
            updated_attempt if item.custom_id == result.custom_id else item
            for item in unit.attempts
        )
        if rejection:
            units[unit.unit_id] = _retry(replace(unit, attempts=attempts), rejection)
        else:
            units[unit.unit_id] = replace(
                unit,
                status="accepted",
                attempts=attempts,
                accepted=AcceptedBatchResult(
                    result.content,
                    result.usage,
                    cost,
                    result.model_name,
                    sanitize_response_metadata(result.raw_metadata),
                ),
            )
    for error in results.errors:
        if error.custom_id not in pending or error.custom_id in duplicates:
            continue
        unit = pending[error.custom_id]
        attempt = next(item for item in unit.attempts if item.custom_id == error.custom_id)
        attempts = tuple(
            _failed_attempt(item, error, model_of(ref.pool_model_name))
            if item.custom_id == error.custom_id
            else item
            for item in unit.attempts
        )
        units[unit.unit_id] = _retry(replace(unit, attempts=attempts), error.message)
    if anomalies:
        raise BatchResultError("; ".join(anomalies), snapshot=snapshot)


def _failed_attempt(
    attempt: BatchAttempt, error: BatchProviderError, model: ModelSpec
) -> BatchAttempt:
    failed = replace(
        attempt,
        status="error",
        error=error.message,
        finish_reason=error.finish_reason,
        reasoning_tokens=error.reasoning_tokens,
    )
    if error.usage is None:
        return failed
    return replace(failed, usage=error.usage, cost=_batch_cost(model, error.usage))


def _fail_ref(ref: ProviderBatchRef, units: dict[str, BatchUnitState], reason: str) -> None:
    for key, unit in tuple(units.items()):
        attempts = tuple(
            replace(item, status="error", error=reason)
            if item.custom_id in ref.custom_ids and item.status == "submitted"
            else item
            for item in unit.attempts
        )
        if attempts != unit.attempts:
            units[key] = _retry(replace(unit, attempts=attempts), reason)


async def _submit_ready(
    snapshot: BatchJobSnapshot,
    plan: ExecutionPlan,
    units: dict[str, BatchUnitState],
    request: CompletionRequest,
    model_of: ModelOf,
    backend_of: BackendOf,
) -> tuple[list[ProviderBatchRef], BatchSubmissionError | None]:

    plan_units = {unit.id: unit for unit in (*plan.work_units, *plan.reduce_units)}
    ready: list[tuple[WorkUnit | ReduceRequest, BatchUnitState, ModelSpec]] = []
    for key, state in tuple(units.items()):
        if state.status not in {"pending", "retryable"}:
            continue
        raw = plan_units[key]
        if isinstance(raw, ReduceUnit):
            if not all(units[item].status == "accepted" for item in raw.chunk_unit_ids):
                continue
            executable: WorkUnit | ReduceRequest = build_reduce_request(
                raw,
                [
                    (index, cast(AcceptedBatchResult, units[item].accepted).content)
                    for index, item in enumerate(raw.chunk_unit_ids)
                ],
            )
        else:
            executable = raw
        if state.next_candidate >= len(state.candidate_models):
            units[key] = replace(state, status="exhausted")
            continue
        model = model_of(state.candidate_models[state.next_candidate])
        ready.append((executable, state, model))
    grouped: dict[str, list[tuple[WorkUnit | ReduceRequest, BatchUnitState, ModelSpec]]] = (
        defaultdict(list)
    )
    for item in ready:
        grouped[item[2].name].append(item)
    refs: list[ProviderBatchRef] = []
    submission_error: BatchSubmissionError | None = None
    for model_name, group in grouped.items():
        model = model_of(model_name)
        backend = backend_of(model_name)
        calls = {unit.id: build_provider_call(unit, model, request) for unit, _, _ in group}
        items = [
            BatchItem(
                custom_id=_custom_id(snapshot.id, unit.id, state.next_candidate),
                line=backend.encode_request_line(
                    calls[unit.id],
                    custom_id=_custom_id(snapshot.id, unit.id, state.next_candidate),
                ),
                work_unit_id=unit.id,
                estimated_input_tokens=unit.input_tokens,
            )
            for unit, state, _ in group
        ]
        limits = backend.effective_limits(model)
        shards = _shard(items, limits)
        active = sum(
            1
            for ref in (*snapshot.provider_batches, *refs)
            if not ref.terminal
            and QuotaKey.for_model(model_of(ref.pool_model_name)) == QuotaKey.for_model(model)
        )
        available = (
            len(shards)
            if limits.max_active_batches is None
            else max(0, limits.max_active_batches - active)
        )
        for shard_index, shard in enumerate(shards[:available]):
            key = canonical_hash(
                {
                    "job": snapshot.id,
                    "model": model_name,
                    "shard": shard_index,
                    "items": [(item.custom_id, item.line.decode("utf-8")) for item in shard],
                }
            )
            try:
                ref = await backend.find_submission(key, model)
                if ref is None:
                    ref = await backend.submit(shard, model, submission_key=key)
            except Exception as exc:
                if _structural_provider_error(exc):
                    for item in shard:
                        state = units[item.work_unit_id]
                        failed_attempt = BatchAttempt(
                            requested_output_tokens=calls[item.work_unit_id].max_output_tokens,
                            model_name=model_name,
                            submission_key=key,
                            custom_id=item.custom_id,
                            status="error",
                            error=f"structural provider submission error: {exc}",
                        )
                        units[item.work_unit_id] = _retry(
                            replace(
                                state,
                                attempts=(*state.attempts, failed_attempt),
                                next_candidate=state.next_candidate + 1,
                            ),
                            f"structural provider submission error: {exc}",
                        )
                    continue
                submission_error = submission_error or BatchSubmissionError(
                    f"provider batch submission failed: {exc}"
                )
                continue
            ref = replace(
                ref,
                custom_ids=tuple(item.custom_id for item in shard),
                submission_key=key,
            )
            refs.append(ref)
            for item in shard:
                state = units[item.work_unit_id]
                attempt = BatchAttempt(
                    requested_output_tokens=calls[item.work_unit_id].max_output_tokens,
                    model_name=model_name,
                    submission_key=key,
                    custom_id=item.custom_id,
                    status="submitted",
                )
                units[item.work_unit_id] = replace(
                    state,
                    status="submitted",
                    attempts=(*state.attempts, attempt),
                    next_candidate=state.next_candidate + 1,
                )
    return refs, submission_error
