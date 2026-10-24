
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from lmpool.config import (
    BatchExecutionConfig,
    PoolConfig,
    PoolKind,
    TokenizationConfig,
    TokenizationKind,
)
from lmpool.model import ModelLimits, ModelPricing, ModelSpec, PoolPolicy

from .fixtures import DEFAULT_FIXTURE_PACKAGE, scenario_model


def scripted_config(
    config: PoolConfig,
    scenario: str,
    *,
    state: Path | None = None,
    scope: str = "default",
    models: Mapping[str, str] | None = None,
    fixture_package: str = DEFAULT_FIXTURE_PACKAGE,
) -> PoolConfig:
    return replace(
        config,
        models=tuple(
            replace(
                model,
                provider="scripted",
                provider_options={},
                connection=None,
                connection_profile=None,
                model=scenario_model(
                    scenario if models is None else models.get(model.name, scenario),
                    state=state,
                    scope=scope,
                    fixture_package=fixture_package,
                ),
            )
            for model in config.models
        ),
        tokenization=TokenizationConfig(kind=TokenizationKind.HEURISTIC),
        batch=(
            replace(config.batch or BatchExecutionConfig(), polling_interval_seconds=0.001)
            if config.kind is PoolKind.BATCH
            else config.batch
        ),
    )


def example_pool_config(
    scenario: str,
    *,
    state: Path | None = None,
    scope: str = "default",
    models: Mapping[str, str] | None = None,
    fixture_package: str = DEFAULT_FIXTURE_PACKAGE,
) -> PoolConfig:
    return PoolConfig(
        kind=PoolKind.ONLINE,
        models=tuple(
            ModelSpec(
                name=name,
                provider="scripted",
                model=scenario_model(
                    selection, state=state, scope=scope, fixture_package=fixture_package
                ),
                limits=ModelLimits(8192, 1024, 2),
                pricing=ModelPricing(Decimal(1), Decimal(1)),
            )
            for name, selection in (models or {"reviewer": scenario}).items()
        ),
        policy=PoolPolicy(),
        tokenization=TokenizationConfig(kind=TokenizationKind.HEURISTIC),
    )
