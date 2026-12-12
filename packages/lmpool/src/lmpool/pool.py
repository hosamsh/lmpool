from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from lmpool.backend_construction import _cleanup_failed, build_provider_backends
from lmpool.backends.base import Backend
from lmpool.config import PoolConfig, PoolKind, validate_pool_consumption
from lmpool.connections import effective_secret_env, resolve_model_connections
from lmpool.contracts import AcceptedUnit
from lmpool.decision.execution import DecisionExecutor
from lmpool.decision.types import DecisionBackend, DecisionCall, DecisionResult
from lmpool.errors import (
    ConfigurationError,
    NoModelsConfiguredError,
    PoolClosedError,
)
from lmpool.execution.budget_guard import CostBudgetGuard
from lmpool.execution.executor import Executor, ResultValidator
from lmpool.execution.health import CircuitBreakerPolicy, HealthRegistry
from lmpool.execution.retry import RetryPolicy
from lmpool.execution.run_loop import AcceptedObserver
from lmpool.execution.units import ExecutionObserver
from lmpool.logging import get_logger
from lmpool.model import ModelSpec, PoolPolicy
from lmpool.planning.budget import AdditionalInputCapacity, compute_additional_input_capacity
from lmpool.planning.estimator import TokenEstimator, build_estimator
from lmpool.planning.explanation import CostForecastProvider, PlanPreview
from lmpool.planning.plan import ExecutionPlan
from lmpool.planning.planner import Planner
from lmpool.pool_options import DecisionDefaults, PoolExecutionConfig, PoolPlanningConfig
from lmpool.providers import ProviderRegistry, discovered_providers, validate_provider_models
from lmpool.request import CompletionRequest, Message
from lmpool.request_options import UNSET, RequestOptions, Unset
from lmpool.response import CompletionResponse
from lmpool.runtime import PoolRuntime
from lmpool.scheduling.capacity import CapacityState
from lmpool.scheduling.scheduler import Scheduler
from lmpool.tracing import FileJobTraceRecorder, JobTraceConfig, JobTraceRecorder

logger = get_logger("pool")


class PoolConfigurationError(ConfigurationError):
    pass


class OnlinePool:
    kind = PoolKind.ONLINE

    def __init__(
        self,
        *,
        models: Iterable[ModelSpec],
        policy: PoolPolicy | None = None,
        backends: Mapping[str, Backend] | None = None,
        planner: Planner | None = None,
        scheduler: Scheduler | None = None,
        capacity_state: CapacityState | None = None,
        executor: Executor | None = None,
        trace_config: JobTraceConfig | None = None,
        trace_recorder: JobTraceRecorder | None = None,
        circuit_breaker: CircuitBreakerPolicy | None = None,
        retry_policy: RetryPolicy | None = None,
        health: HealthRegistry | None = None,
        estimator: TokenEstimator | None = None,
        forecast_provider: CostForecastProvider | None = None,
        runtime: PoolRuntime | None = None,
        provider_registry: ProviderRegistry | None = None,
        decision_backends: Mapping[str, DecisionBackend] | None = None,
        request_defaults: RequestOptions | None = None,
        execution: PoolExecutionConfig | None = None,
        planning: PoolPlanningConfig | None = None,
        decision_defaults: DecisionDefaults | None = None,
    ) -> None:
        if trace_config is not None and trace_recorder is not None:
            raise PoolConfigurationError("Provide trace_config or trace_recorder, not both.")
        if health is not None and circuit_breaker is not None:
            raise PoolConfigurationError("Provide circuit_breaker or health, not both.")
        if executor is not None and retry_policy is not None:
            raise PoolConfigurationError(
                "Provide retry_policy or executor, not both; an injected executor "
                "already owns its retry policy."
            )
        if runtime is not None and capacity_state is not None:
            raise PoolConfigurationError(
                "Provide runtime or capacity_state, not both; an injected capacity "
                "state already owns its quota ledgers."
            )
        self.models: tuple[ModelSpec, ...] = tuple(models)
        self._source_path: Path | None = None
        self.forecast_provider = forecast_provider
        if not self.models:
            raise NoModelsConfiguredError("OnlinePool requires at least one model.")
        self.policy = policy if policy is not None else PoolPolicy()
        self.request_defaults = (request_defaults or RequestOptions()).require_supported()
        self.execution = execution or PoolExecutionConfig()
        self.planning = planning or PoolPlanningConfig()
        self.decision_defaults = decision_defaults or DecisionDefaults()
        self.execution.require_supported()
        self.planning.require_supported()
        self.decision_defaults.require_supported()
        if executor is not None and execution is not None:
            raise PoolConfigurationError("An injected executor owns its execution policy")
        if planner is not None and planning is not None and planner.planning != planning:
            raise PoolConfigurationError("Injected planner must match the planning policy")
        self.trace_recorder = trace_recorder or (
            FileJobTraceRecorder(trace_config) if trace_config is not None else None
        )
        self._owns_runtime = runtime is None and capacity_state is None
        self._runtime = (
            runtime if runtime is not None else (PoolRuntime() if capacity_state is None else None)
        )
        self.provider_registry = provider_registry or discovered_providers()
        self.models = resolve_model_connections(
            self.models,
            registry=self.provider_registry,
            env=effective_secret_env(),
            injected=frozenset(backends or {}) | frozenset(decision_backends or {}),
        )
        validate_provider_models(self.models, self.provider_registry)
        self.capacity_state = (
            capacity_state
            if capacity_state is not None
            else CapacityState(models=self.models, runtime=self._runtime)
        )
        self.backends, self._owned_backends = _build_backends(
            self.models, backends or {}, self.provider_registry
        )
        try:
            (
                self._decision_backends,
                self._owned_decision_backends,
            ) = _build_decision_backends(
                self.models,
                decision_backends or {},
                self.backends,
                backends or {},
                self.provider_registry,
            )
        except BaseException:
            _cleanup_failed(self._owned_backends)
            raise
        self.health = health or HealthRegistry(policy=circuit_breaker or CircuitBreakerPolicy())
        self.planner = (
            planner
            if planner is not None
            else Planner(
                models=self.models, policy=self.policy, estimator=estimator, planning=self.planning
            )
            if estimator is not None
            else Planner(models=self.models, policy=self.policy, planning=self.planning)
        )
        self.scheduler = (
            scheduler
            if scheduler is not None
            else Scheduler(
                models=self.models,
                policy=self.policy,
                capacity_state=self.capacity_state,
                health=self.health,
            )
        )
        self.executor = executor or Executor(
            models=self.models,
            backends=self.backends,
            policy=self.policy,
            scheduler=self.scheduler,
            capacity_state=self.capacity_state,
            trace_recorder=self.trace_recorder,
            health=self.health,
            retry_policy=retry_policy,
            capacity_timeout_seconds=self.execution.capacity_wait_timeout_seconds,
        )
        if self.scheduler.health is not self.health or self.executor.health is not self.health:
            raise PoolConfigurationError(
                "Injected scheduler and executor must share the pool's HealthRegistry. "
                "Pass health=<the same registry> to both, or let OnlinePool build them."
            )
        self._decision_executor = DecisionExecutor(
            models=self.models,
            backends=self._decision_backends,
            health=self.health,
            capacity_state=self.capacity_state,
            estimator=self.planner.estimator,
            retry_policy=retry_policy,
            capacity_timeout_seconds=self.execution.capacity_wait_timeout_seconds,
            output_reserve_tokens=self.decision_defaults.output_reserve_tokens,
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
            self.models,
            fixed_input_tokens=self.estimator.count_messages(tuple(fixed_messages)),
            max_output_tokens=max_output_tokens,
            max_subrequests=self.policy.max_parallel_subrequests,
        )

    def plan(self, request: CompletionRequest) -> ExecutionPlan:
        return self.planner.plan(request.with_defaults(self.request_defaults))

    def explain(self, request: CompletionRequest) -> PlanPreview:
        preview = self.planner.explain(request.with_defaults(self.request_defaults))
        if self.forecast_provider is None:
            return preview
        return replace(
            preview,
            forecast=self.forecast_provider.forecast(preview.plan),
        )

    def _assert_open(self) -> None:
        if self._closed:
            raise PoolClosedError("this pool is closed; create a new pool to execute work")

    async def execute_plan(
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
        self._assert_open()
        return await self.executor.execute(
            request.with_defaults(self.request_defaults),
            plan,
            validate_result=validate_result,
            on_accepted=on_accepted,
            observer=observer,
            initial_completed=initial_completed,
            max_attempts=max_attempts,
            cost_budget_guard=cost_budget_guard,
        )

    async def complete(
        self,
        request: CompletionRequest,
        *,
        validate_result: ResultValidator | None = None,
    ) -> CompletionResponse:
        self._assert_open()
        plan = await asyncio.to_thread(self.plan, request)
        return await self.execute_plan(request, plan, validate_result=validate_result)

    async def decide(
        self,
        call: DecisionCall,
        *,
        timeout_seconds: float | None = None,
        max_attempts: int | None = None,
    ) -> DecisionResult:
        self._assert_open()
        return await self._decision_executor.decide(
            call, timeout_seconds=timeout_seconds, max_attempts=max_attempts
        )

    @property
    def runtime(self) -> PoolRuntime | None:
        return self._runtime

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        failures: list[Exception] = []
        cancelled = False
        for backend in (*self._owned_backends, *self._owned_decision_backends):
            closer = getattr(backend, "aclose", None)
            if not callable(closer):
                continue
            try:
                await closer()
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                failures.append(exc)
        if self._owns_runtime and self._runtime is not None:
            try:
                await self._runtime.aclose()
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                failures.append(exc)
        if cancelled:
            raise asyncio.CancelledError
        if failures:
            raise ExceptionGroup("pool close failed for some owned resources", failures)

    async def __aenter__(self) -> OnlinePool:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


def _build_backends(
    models: Iterable[ModelSpec],
    provided: Mapping[str, Backend],
    registry: ProviderRegistry,
) -> tuple[dict[str, Backend], tuple[Backend, ...]]:
    return build_provider_backends(
        tuple(models), provided, registry, capability="online_completion"
    )


def _build_decision_backends(
    models: Iterable[ModelSpec],
    provided: Mapping[str, DecisionBackend],
    completion_backends: Mapping[str, Backend],
    injected_completion: Mapping[str, Backend],
    registry: ProviderRegistry,
) -> tuple[dict[str, DecisionBackend], tuple[DecisionBackend, ...]]:
    models = tuple(models)
    shared: dict[str, Backend | DecisionBackend] = {
        key: backend
        for key, backend in {**completion_backends, **injected_completion}.items()
        if isinstance(backend, DecisionBackend)
    }
    for model in models:
        adapter = registry.adapter(model.provider)
        if (
            adapter is not None
            and adapter.capabilities.decisions
            and not (model.name in injected_completion or model.provider in injected_completion)
            and model.name in completion_backends
        ):
            shared[model.name] = completion_backends[model.name]
    return build_provider_backends(
        tuple(models),
        provided,
        registry,
        capability="decisions",
        protocol=DecisionBackend,
        existing=shared,
        skip_unsupported=True,
    )


def load_pool(
    path: str | Path,
    *,
    backends: Mapping[str, Backend] | None = None,
    decision_backends: Mapping[str, DecisionBackend] | None = None,
    forecast_provider: CostForecastProvider | None = None,
    runtime: PoolRuntime | None = None,
) -> OnlinePool:
    from lmpool.config import load_pool_config

    pool = build_pool(
        load_pool_config(path),
        source_path=path,
        backends=backends,
        decision_backends=decision_backends,
        forecast_provider=forecast_provider,
        runtime=runtime,
    )
    assert isinstance(pool, OnlinePool)
    return pool


def build_pool(
    config: PoolConfig,
    *,
    source_path: str | Path | None = None,
    backends: Mapping[str, Backend] | None = None,
    decision_backends: Mapping[str, DecisionBackend] | None = None,
    forecast_provider: CostForecastProvider | None = None,
    runtime: PoolRuntime | None = None,
    provider_registry: ProviderRegistry | None = None,
) -> OnlinePool:
    if config.kind is PoolKind.BATCH:
        raise ConfigurationError(
            "kind: batch pools are built by the lmpool-batch package; "
            "use lmpool_batch.pool.build_pool for provider batch pools"
        )
    validate_pool_consumption(config)
    pool = OnlinePool(
        models=config.models,
        policy=config.policy,
        backends=backends,
        decision_backends=decision_backends,
        planner=Planner(
            models=config.models,
            policy=config.policy,
            estimator=build_estimator(config),
            planning=config.planning,
        ),
        trace_config=config.trace_config,
        circuit_breaker=config.circuit_breaker,
        retry_policy=config.retry,
        forecast_provider=forecast_provider,
        runtime=runtime,
        provider_registry=provider_registry,
        request_defaults=config.request_defaults,
        execution=config.execution,
        planning=config.planning,
        decision_defaults=config.decision_defaults,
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
    if config.kind is PoolKind.BATCH:
        raise ConfigurationError(
            "kind: batch pools are budgeted by the lmpool-batch package; "
            "use lmpool_batch.pool.additional_input_capacity_from_config "
            "for provider batch pools"
        )
    if isinstance(max_output_tokens, Unset):
        default = config.request_defaults.max_output_tokens
        max_output_tokens = None if isinstance(default, Unset) else default
    return compute_additional_input_capacity(
        config.models,
        fixed_input_tokens=estimator.count_messages(tuple(fixed_messages)),
        max_output_tokens=max_output_tokens,
        max_subrequests=config.policy.max_parallel_subrequests,
    )
