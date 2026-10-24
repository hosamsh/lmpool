
from __future__ import annotations

import asyncio
import uuid
from dataclasses import replace
from typing import Any, cast

from lmpool.batch.models import ProviderBatchRef
from lmpool.batch.protocol import BatchBackend
from lmpool.errors import (
    BatchBackendConfigurationError,
    BatchCancellationError,
    BatchError,
    BatchNotCompleteError,
    BatchPoolMismatchError,
    BatchValidatorMismatchError,
)
from lmpool.execution.units import ResultValidator
from lmpool.model import ModelSpec
from lmpool.request import CompletionRequest
from lmpool.response import CompletionResponse
from lmpool.serialization import canonical_hash

from lmpool_batch import planning
from lmpool_batch.configuration import validate_request_options
from lmpool_batch.models import (
    SCHEMA_VERSION,
    BatchJobSnapshot,
    BatchUnitState,
)
from lmpool_batch.planning import (
    batch_models,
    plan_dict,
    pool_fingerprint,
    request_to_dict,
)
from lmpool_batch.reconciliation import (
    _gone_provider_ref,
    _provider_says_gone,
    reconcile,
    utc_now,
)


def prepare_submission(
    pool: Any,
    request: CompletionRequest,
    *,
    validate_result: ResultValidator | None,
    validator_id: str | None,
) -> ProviderBatchOperation:
    validate_request_options(request.options)

    if validate_result is not None and not validator_id:
        raise BatchValidatorMismatchError(
            "validator_id is required when validate_result is supplied"
        )
    models, _ = batch_models(pool.models, pool.backends)
    request_value = request_to_dict(request)
    plan = planning.make_plan(models, pool.policy, request, pool.estimator, pool.planner.planning)
    now = utc_now()
    units = tuple(
        BatchUnitState(
            unit_id=unit.id,
            status="pending",
            candidate_models=tuple(item.model_name for item in unit.candidate_assignments),
        )
        for unit in (*plan.work_units, *plan.reduce_units)
    )
    snapshot = BatchJobSnapshot(
        schema_version=SCHEMA_VERSION,
        id=uuid.uuid4().hex,
        status="submitted",
        request=request_value,
        pool_fingerprint=pool_fingerprint(pool.models, pool.policy),
        plan_fingerprint=canonical_hash(plan_dict(plan)),
        selected_models=tuple(model.name for model in models),
        plan=plan_dict(plan),
        units=units,
        provider_batches=(),
        validator_id=validator_id,
        trace_id=uuid.uuid4().hex,
        created_at=now,
        updated_at=now,
        execution=pool.execution,
    )
    return ProviderBatchOperation(pool, snapshot, validate_result=validate_result)


def attach(
    pool: Any,
    snapshot: BatchJobSnapshot,
    *,
    validate_result: ResultValidator | None,
    validator_id: str | None,
) -> ProviderBatchOperation:
    if snapshot.pool_fingerprint != pool_fingerprint(pool.models, pool.policy):
        raise BatchPoolMismatchError("batch snapshot does not match this pool configuration")
    needs_validator = snapshot.status != "completed" or snapshot.response is None
    if (
        snapshot.validator_id is not None
        and needs_validator
        and (validator_id != snapshot.validator_id or validate_result is None)
    ):
        raise BatchValidatorMismatchError(
            f"batch snapshot requires validator {snapshot.validator_id!r}"
        )
    if snapshot.validator_id is not None and validator_id not in {None, snapshot.validator_id}:
        raise BatchValidatorMismatchError(
            f"batch snapshot uses validator {snapshot.validator_id!r}, not {validator_id!r}"
        )
    if snapshot.validator_id is None and (validator_id is not None or validate_result is not None):
        raise BatchValidatorMismatchError("snapshot was submitted without a caller validator")
    return ProviderBatchOperation(pool, snapshot, validate_result=validate_result)


def attach_for_cancellation(pool: Any, snapshot: BatchJobSnapshot) -> ProviderBatchOperation:
    operation = ProviderBatchOperation(
        pool,
        snapshot,
        validate_result=None,
        cancellation_only=True,
    )
    for ref in snapshot.provider_batches:
        operation.bind_backend(ref.pool_model_name)
    return operation


class ProviderBatchOperation:
    def __init__(
        self,
        pool: Any,
        snapshot: BatchJobSnapshot,
        *,
        validate_result: ResultValidator | None,
        cancellation_only: bool = False,
    ) -> None:
        self._pool = pool
        self._snapshot = snapshot
        self._validator = validate_result
        self._cancellation_only = cancellation_only
        self._lock = asyncio.Lock()

    @property
    def id(self) -> str:
        return self._snapshot.id

    @property
    def snapshot(self) -> BatchJobSnapshot:
        return self._snapshot

    async def refresh(self) -> BatchJobSnapshot:
        async with self._lock:
            self._pool._assert_open()
            if self._cancellation_only:
                raise BatchPoolMismatchError(
                    "pool changed after submission; this handle supports cancellation only",
                    snapshot=self._snapshot,
                )
            return await self._reconcile()

    async def cancel(self) -> BatchJobSnapshot:
        async with self._lock:
            self._pool._assert_open()
            current = self.request_cancellation()
            refs: list[ProviderBatchRef] = []
            errors: dict[str, str] = {}
            for ref in current.provider_batches:
                if ref.terminal:
                    refs.append(ref)
                    continue
                try:
                    refs.append(
                        await self.backend(ref.pool_model_name).cancel(
                            ref, self.model(ref.pool_model_name)
                        )
                    )
                except Exception as exc:
                    if _provider_says_gone(exc):
                        refs.append(_gone_provider_ref(ref, exc))
                    else:
                        refs.append(ref)
                    errors[ref.external_batch_id] = str(exc)
            status = "cancelled" if all(ref.terminal for ref in refs) else "cancelling"
            terminal = utc_now() if status == "cancelled" else None
            self._snapshot = replace(
                current,
                provider_batches=tuple(refs),
                cancellation_errors=errors,
                status=cast(Any, status),
                terminal_at=terminal,
                updated_at=utc_now(),
            )
            if errors and status != "cancelled":
                raise BatchCancellationError(
                    "one or more provider cancellations failed", snapshot=self._snapshot
                )
            return self._snapshot

    def request_cancellation(self) -> BatchJobSnapshot:
        self._pool._assert_open()
        if self._snapshot.cancellation_requested:
            return self._snapshot
        self._snapshot = replace(
            self._snapshot,
            cancellation_requested=True,
            status="cancel_requested",
            updated_at=utc_now(),
        )
        return self._snapshot

    def result(self) -> CompletionResponse:
        if self._snapshot.status != "completed" or self._snapshot.response is None:
            raise BatchNotCompleteError("batch result is not available", snapshot=self._snapshot)
        return self._snapshot.response

    async def _reconcile(self) -> BatchJobSnapshot:
        try:
            reconciled = await reconcile(
                pool=self._pool,
                validator=self._validator,
                snapshot=self._snapshot,
                model_of=self.model,
                backend_of=self.backend,
            )
        except BatchError as exc:
            if isinstance(exc.snapshot, BatchJobSnapshot):
                self._snapshot = exc.snapshot
            raise
        self._snapshot = reconciled
        return reconciled

    def model(self, name: str) -> ModelSpec:
        for model in self._pool.models:
            if model.name == name:
                return model
        raise BatchPoolMismatchError(f"batch model {name!r} is not configured")

    def bind_backend(self, name: str) -> BatchBackend:
        return self.backend(name)

    def backend(self, name: str) -> BatchBackend:
        model = self.model(name)
        backend = self._pool.backends.get(name, self._pool.backends.get(model.provider))
        if not isinstance(backend, BatchBackend):
            raise BatchBackendConfigurationError(
                f"backend for {name!r} does not implement BatchBackend"
            )
        return backend
