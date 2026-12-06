
from __future__ import annotations

import asyncio
import inspect
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from lmpool.backend_construction import build_provider_backends
from lmpool.batch.protocol import BatchBackend
from lmpool.config import BatchExecutionConfig, PoolConfig, PoolKind, validate_pool_consumption
from lmpool.connections import effective_secret_env, resolve_model_connections
from lmpool.errors import (
    BatchBackendConfigurationError,
    BatchCancelledError,
    BatchFailedError,
    BatchNotCompleteError,
    BatchPollRetriesExhaustedError,
    BatchRefreshError,
    ConfigurationError,
    ConflictingQuotaError,
    NoModelsConfiguredError,
    PoolClosedError,
)
from lmpool.execution.units import ResultValidator
from lmpool.model import ModelSpec, PoolPolicy
from lmpool.planning.budget import AdditionalInputCapacity, compute_additional_input_capacity
from lmpool.planning.estimator import TokenEstimator, build_estimator
from lmpool.planning.explanation import CostForecastProvider
from lmpool.planning.plan import ExecutionPlan
from lmpool.planning.planner import Planner
from lmpool.providers import ProviderRegistry, discovered_providers, validate_provider_models
from lmpool.request import CompletionRequest, Message
from lmpool.request_options import UNSET, RequestOptions, Unset
from lmpool.response import CompletionResponse
from lmpool.runtime import PoolRuntime, QuotaKey

from lmpool_batch.engine import (
    ProviderBatchOperation,
    attach,
    attach_for_cancellation,
    batch_models,
    explain,
    prepare_submission,
)
from lmpool_batch.models import BatchJobSnapshot, BatchPlanPreview, batch_model_view


class BatchPool:
    kind = PoolKind.BATCH

    def __init__(
        self,
        *,
        models: Iterable[ModelSpec],
        policy: PoolPolicy | None = None,
        backends: Mapping[str, object] | None = None,
        planner: Planner | None = None,
        forecast_provider: CostForecastProvider | None = None,
        execution: BatchExecutionConfig | None = None,
        provider_registry: ProviderRegistry | None = None,
        request_defaults: RequestOptions | None = None,
    ) -> None:
        self.models = tuple(models)
        self._source_path: Path | None = None
        self.forecast_provider = forecast_provider
        self.execution = execution or BatchExecutionConfig()
        self.request_defaults = (request_defaults or RequestOptions()).require_supported()
        if not self.models:
            raise NoModelsConfiguredError("BatchPool requires at least one model.")
        self.policy = policy or PoolPolicy()
        self.provider_registry = provider_registry or discovered_providers()
        self.models = resolve_model_connections(
            self.models,
            registry=self.provider_registry,
            env=effective_secret_env(),
            injected=frozenset(backends or {}),
        )
        validate_provider_models(self.models, self.provider_registry)
        quota_shapes = {}
        for model in self.models:
            if model.batch is None:
                continue
            key = QuotaKey.for_model(model)
            shape = model.batch.limits
            if key in quota_shapes and quota_shapes[key] != shape:
                raise ConflictingQuotaError(
                    "batch models sharing a connection/deployment quota "
                    "must declare identical batch limits"
                )
            quota_shapes[key] = shape
        self.backends, self._owned_backends = _build_batch_backends(
            self.models, backends or {}, self.provider_registry
        )
        batch_models(self.models, self.backends)
        self.planner = planner or Planner(
            models=tuple(batch_model_view(model) for model in self.models),
            policy=self.policy,
        )
        self._closed = False

    @property
    def estimator(self) -> TokenEstimator:
        return self.planner.estimator

    def additional_input_capacity(
        self,
        *,
        fixed_messages: Sequence[Message],
        max_output_tokens: int | None | Unset = UNSET,
    ) -> AdditionalInputCapacity:
        if isinstance(max_output_tokens, Unset):
            default = self.request_defaults.max_output_tokens
            max_output_tokens = None if isinstance(default, Unset) else default
        return compute_additional_input_capacity(
            tuple(batch_model_view(model) for model in self.models),
            fixed_input_tokens=self.estimator.count_messages(tuple(fixed_messages)),
            max_output_tokens=max_output_tokens,
            max_subrequests=self.policy.max_parallel_subrequests,
        )

    def explain(self, request: CompletionRequest) -> BatchPlanPreview:
        request = request.with_defaults(self.request_defaults)
        preview = replace(
            explain(self, request),
            tokenization_basis=self.planner.explain(request).tokenization_basis,
        )
        if self.forecast_provider is None:
            return preview
        return replace(
            preview,
            forecast=self.forecast_provider.forecast(preview.plan),
        )

    def plan(self, request: CompletionRequest) -> ExecutionPlan:
        return self.explain(request).plan

    def _assert_open(self) -> None:
        if self._closed:
            raise PoolClosedError("this pool is closed; create a new pool to execute work")

    def prepare_submission(
        self,
        request: CompletionRequest,
        *,
        validate_result: ResultValidator | None = None,
        validator_id: str | None = None,
    ) -> ProviderBatchOperation:
        self._assert_open()
        return prepare_submission(
            self,
            request.with_defaults(self.request_defaults),
            validate_result=validate_result,
            validator_id=validator_id,
        )

    def attach(
        self,
        snapshot: BatchJobSnapshot,
        *,
        validate_result: ResultValidator | None = None,
        validator_id: str | None = None,
    ) -> ProviderBatchOperation:
        self._assert_open()
        return attach(
            self,
            snapshot,
            validate_result=validate_result,
            validator_id=validator_id,
        )

    def attach_for_cancellation(self, snapshot: BatchJobSnapshot) -> ProviderBatchOperation:
        self._assert_open()
        return attach_for_cancellation(self, snapshot)

    async def complete(
        self,
        request: CompletionRequest,
        *,
        validate_result: ResultValidator | None = None,
        validator_id: str | None = None,
    ) -> CompletionResponse:
        self._assert_open()
        operation = await asyncio.to_thread(
            self.prepare_submission,
            request,
            validate_result=validate_result,
            validator_id=validator_id,
        )
        started = datetime.fromisoformat(operation.snapshot.created_at)
        deadline_seconds = operation.snapshot.execution.completion_timeout_seconds
        remaining = deadline_seconds - (datetime.now(UTC) - started).total_seconds()
        try:
            async with asyncio.timeout(max(0.0, remaining)):
                consecutive_failures = 0
                while True:
                    try:
                        snapshot = await operation.refresh()
                        consecutive_failures = 0
                    except BatchRefreshError as exc:
                        consecutive_failures += 1
                        snapshot = operation.snapshot
                        if consecutive_failures >= snapshot.execution.max_transient_poll_failures:
                            snapshot = await operation.cancel()
                            raise BatchPollRetriesExhaustedError(
                                "provider batch observation failure ceiling reached",
                                snapshot=snapshot,
                            ) from exc
                    if snapshot.status == "completed":
                        return operation.result()
                    if snapshot.status == "failed":
                        raise BatchFailedError("batch job failed", snapshot=snapshot)
                    if snapshot.status == "cancelled":
                        raise BatchCancelledError("batch job was cancelled", snapshot=snapshot)
                    elapsed = (datetime.now(UTC) - started).total_seconds()
                    if elapsed >= deadline_seconds:
                        raise BatchNotCompleteError(
                            f"Provider batch exceeded {deadline_seconds}s deadline",
                            snapshot=snapshot,
                        )
                    await asyncio.sleep(
                        min(
                            self.execution.polling_interval_seconds,
                            max(0.0, deadline_seconds - elapsed),
                        )
                    )
        except TimeoutError as exc:
            raise BatchNotCompleteError(
                f"Provider batch exceeded {deadline_seconds}s deadline",
                snapshot=operation.snapshot,
            ) from exc

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        failures: list[Exception] = []
        cancelled = False
        for backend in self._owned_backends:
            try:
                await _aclose_value(backend)
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                failures.append(exc)
        if cancelled:
            raise asyncio.CancelledError
        if failures:
            raise ExceptionGroup("batch pool close failed for some owned backends", failures)

    async def __aenter__(self) -> BatchPool:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


__all__ = [
    "BatchPool",
    "additional_input_capacity_from_config",
    "build_pool",
    "load_pool",
]


async def _aclose_value(value: object) -> None:
    closer = getattr(value, "aclose", None)
    if callable(closer):
        result = closer()
        if inspect.isawaitable(result):
            await result


def load_pool(
    path: str | Path,
    *,
    backends: Mapping[str, object] | None = None,
    forecast_provider: CostForecastProvider | None = None,
    runtime: PoolRuntime | None = None,
) -> BatchPool:
    from lmpool.config import load_pool_config

    pool = build_pool(
        load_pool_config(path),
        source_path=path,
        backends=backends,
        forecast_provider=forecast_provider,
        runtime=runtime,
    )
    assert isinstance(pool, BatchPool)
    return pool


def build_pool(
    config: PoolConfig,
    *,
    source_path: str | Path | None = None,
    backends: Mapping[str, object] | None = None,
    forecast_provider: CostForecastProvider | None = None,
    runtime: PoolRuntime | None = None,
    provider_registry: ProviderRegistry | None = None,
) -> BatchPool:
    if config.kind is not PoolKind.BATCH:
        raise ConfigurationError(
            f"kind: {config.kind.value} pools are built by lmpool.pool.build_pool; "
            "lmpool_batch builds provider batch pools only"
        )
    validate_pool_consumption(config)
    pool = BatchPool(
        models=config.models,
        policy=config.policy,
        backends=backends,
        planner=Planner(
            models=config.models,
            policy=config.policy,
            estimator=build_estimator(config),
            planning=config.planning,
        ),
        forecast_provider=forecast_provider,
        execution=config.batch,
        provider_registry=provider_registry,
        request_defaults=config.request_defaults,
    )
    pool._source_path = None if source_path is None else Path(source_path).resolve()
    return pool


def additional_input_capacity_from_config(
    config: PoolConfig,
    *,
    estimator: TokenEstimator,
    fixed_messages: Sequence[Message],
    max_output_tokens: int | None | Unset = UNSET,
) -> AdditionalInputCapacity:
    if config.kind is not PoolKind.BATCH:
        raise ConfigurationError(
            f"kind: {config.kind.value} pools are budgeted by "
            "lmpool.pool.additional_input_capacity_from_config; "
            "lmpool_batch budgets batch pools only"
        )
    if isinstance(max_output_tokens, Unset):
        default = config.request_defaults.max_output_tokens
        max_output_tokens = None if isinstance(default, Unset) else default
    return compute_additional_input_capacity(
        tuple(batch_model_view(model) for model in config.models),
        fixed_input_tokens=estimator.count_messages(tuple(fixed_messages)),
        max_output_tokens=max_output_tokens,
        max_subrequests=config.policy.max_parallel_subrequests,
    )


def _build_batch_backends(
    models: Iterable[ModelSpec],
    provided: Mapping[str, object],
    registry: ProviderRegistry,
) -> tuple[dict[str, object], tuple[object, ...]]:
    return build_provider_backends(
        tuple(models),
        provided,
        registry,
        capability="provider_batch",
        protocol=BatchBackend,
        protocol_error=BatchBackendConfigurationError,
    )
