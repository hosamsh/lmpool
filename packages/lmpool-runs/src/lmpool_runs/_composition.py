
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lmpool.config import PoolConfig, PoolKind, validate_pool_consumption
from lmpool.errors import ConfigurationError
from lmpool.planning.budget import AdditionalInputCapacity
from lmpool.planning.estimator import TokenEstimator
from lmpool.planning.explanation import CostForecastProvider
from lmpool.pool import OnlinePool
from lmpool.pool import additional_input_capacity_from_config as online_capacity
from lmpool.pool import build_pool as build_online_pool
from lmpool.providers import ProviderRegistry, discovered_providers, validate_provider_models
from lmpool.request import Message
from lmpool.request_options import RequestOptions
from lmpool.runtime import PoolRuntime
from lmpool_batch.configuration import validate_request_options as validate_batch_request_options
from lmpool_batch.pool import BatchPool
from lmpool_batch.pool import additional_input_capacity_from_config as batch_capacity
from lmpool_batch.pool import build_pool as build_batch_pool

__all__ = ["build_runtime_pool", "validate_pool_options"]


def compilation_capacity(
    config: PoolConfig,
    *,
    estimator: TokenEstimator,
    fixed_messages: Sequence[Message],
    max_output_tokens: int | None = None,
) -> AdditionalInputCapacity:
    budget = batch_capacity if config.kind is PoolKind.BATCH else online_capacity
    return budget(
        config,
        estimator=estimator,
        fixed_messages=fixed_messages,
        max_output_tokens=max_output_tokens,
    )


def validate_request_options(kind: PoolKind, options: RequestOptions) -> None:
    if kind is PoolKind.BATCH:
        validate_batch_request_options(options)


def validate_pool_options(
    config: PoolConfig, *, provider_registry: ProviderRegistry | None = None
) -> None:
    validate_pool_consumption(config)
    validate_provider_models(config.models, provider_registry or discovered_providers())


def build_runtime_pool(
    config: PoolConfig,
    *,
    source_path: str | Path | None = None,
    backends: Mapping[str, Any] | None = None,
    forecast_provider: CostForecastProvider | None = None,
    runtime: PoolRuntime | None = None,
    provider_registry: ProviderRegistry | None = None,
) -> OnlinePool | BatchPool:
    if config.kind is PoolKind.BATCH:
        return build_batch_pool(
            config,
            source_path=source_path,
            backends=backends,
            forecast_provider=forecast_provider,
            runtime=runtime,
            provider_registry=provider_registry,
        )
    if config.kind is PoolKind.ONLINE:
        return build_online_pool(
            config,
            source_path=source_path,
            backends=backends,
            forecast_provider=forecast_provider,
            runtime=runtime,
            provider_registry=provider_registry,
        )
    raise ConfigurationError(f"unknown pool kind: {config.kind!r}")
