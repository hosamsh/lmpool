from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType
from typing import Any, cast

from .connections import ConnectionBinding
from .errors import InvalidModelConfigError, InvalidPolicyError
from .scoring import PolicyObjective
from .validation import (
    freeze_value,
    require_decimal,
    require_finite_number,
    require_json_value,
    require_non_empty_string,
    require_optional_positive_int,
    require_positive_int,
)

ProviderName = str


class SplitStrategy(StrEnum):
    FIT_ONLY = "fit_only"
    THROUGHPUT = "throughput"


class CostBound(StrEnum):
    OPTIMISTIC = "optimistic"
    PESSIMISTIC = "pessimistic"


_PROVIDER_ALIASES: dict[str, str] = {
    "azureopenai": "azure_openai",
}


def normalize_provider_name(value: str) -> ProviderName:
    if not isinstance(value, str):
        raise InvalidModelConfigError("provider must be a string")
    normalized = value.strip().lower().replace("-", "_")
    if not normalized:
        raise InvalidModelConfigError("provider must be a non-empty string")
    return _PROVIDER_ALIASES.get(normalized, normalized)


@dataclass(frozen=True, slots=True)
class ModelLimits:
    context_window: int
    max_output_tokens: int
    max_parallel_requests: int
    tokens_per_minute: int | None = None
    requests_per_minute: int | None = None
    fit_margin: float = 0.05

    @property
    def effective_context_window(self) -> int:
        return max(1, math.floor(self.context_window * (1.0 - self.fit_margin)))

    def __post_init__(self) -> None:
        if not isinstance(self.fit_margin, int | float) or isinstance(self.fit_margin, bool):
            raise InvalidModelConfigError("fit_margin must be a number")
        if not 0.0 <= float(self.fit_margin) < 1.0:
            raise InvalidModelConfigError("fit_margin must be in [0.0, 1.0)")
        require_positive_int(
            self.context_window,
            "context_window",
            error_cls=InvalidModelConfigError,
        )
        require_positive_int(
            self.max_output_tokens,
            "max_output_tokens",
            error_cls=InvalidModelConfigError,
        )
        require_positive_int(
            self.max_parallel_requests,
            "max_parallel_requests",
            error_cls=InvalidModelConfigError,
        )
        require_optional_positive_int(
            self.tokens_per_minute,
            "tokens_per_minute",
            error_cls=InvalidModelConfigError,
        )
        require_optional_positive_int(
            self.requests_per_minute,
            "requests_per_minute",
            error_cls=InvalidModelConfigError,
        )

    def fit(
        self,
        *,
        total_reserved_tokens: int,
        output_tokens: int,
        check_output: bool = True,
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        if check_output and output_tokens > self.max_output_tokens:
            reasons.append("requested_output_tokens_exceeds_model_max")
        if total_reserved_tokens > self.effective_context_window:
            reasons.append("context_window_exceeded")
        if self.tokens_per_minute is not None and total_reserved_tokens > self.tokens_per_minute:
            reasons.append("tokens_per_minute_exceeded")
        return tuple(reasons)

    def context_input_limits(
        self,
        *,
        output_tokens: int,
        max_subrequests: int,
    ) -> tuple[int, int]:
        context_budget = self.effective_context_window - output_tokens
        hard = context_budget
        preferred = context_budget
        if self.tokens_per_minute is not None:
            max_parallel = max(1, min(self.max_parallel_requests, max_subrequests))
            hard = min(hard, self.tokens_per_minute - output_tokens)
            preferred = min(preferred, int(self.tokens_per_minute / max_parallel) - output_tokens)
        return preferred, hard


@dataclass(frozen=True, slots=True)
class BatchLimits:
    max_enqueued_input_tokens: int | None = None
    max_requests_per_batch: int | None = None
    max_input_bytes: int | None = None
    max_active_batches: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_enqueued_input_tokens",
            "max_requests_per_batch",
            "max_input_bytes",
            "max_active_batches",
        ):
            require_optional_positive_int(
                getattr(self, name), name, error_cls=InvalidModelConfigError
            )


@dataclass(frozen=True, slots=True)
class BatchModelConfig:
    limits: BatchLimits = BatchLimits()

    def __post_init__(self) -> None:
        if not isinstance(self.limits, BatchLimits):
            raise InvalidModelConfigError("batch.limits must be a BatchLimits instance")


@dataclass(frozen=True, slots=True)
class ModelPricing:
    input_per_1m: Decimal
    output_per_1m: Decimal
    cached_input_per_1m: Decimal | None = None
    batch_input_per_1m: Decimal | None = None
    batch_output_per_1m: Decimal | None = None
    batch_cached_input_per_1m: Decimal | None = None
    cache_write_input_per_1m: Decimal | None = None
    batch_cache_write_input_per_1m: Decimal | None = None

    def __post_init__(self) -> None:
        require_decimal(self.input_per_1m, "input_per_1m", error_cls=InvalidModelConfigError)
        require_decimal(
            self.output_per_1m,
            "output_per_1m",
            error_cls=InvalidModelConfigError,
        )
        if self.input_per_1m <= 0:
            raise InvalidModelConfigError("input_per_1m must be positive")
        if self.output_per_1m <= 0:
            raise InvalidModelConfigError("output_per_1m must be positive")
        if self.cached_input_per_1m is not None:
            require_decimal(
                self.cached_input_per_1m,
                "cached_input_per_1m",
                error_cls=InvalidModelConfigError,
            )
            if self.cached_input_per_1m <= 0:
                raise InvalidModelConfigError("cached_input_per_1m must be positive")
        for name in (
            "batch_input_per_1m",
            "batch_output_per_1m",
            "batch_cached_input_per_1m",
            "cache_write_input_per_1m",
            "batch_cache_write_input_per_1m",
        ):
            value = getattr(self, name)
            if value is not None:
                require_decimal(value, name, error_cls=InvalidModelConfigError)
                if value <= 0:
                    raise InvalidModelConfigError(f"{name} must be positive")

    def cached_rate(self) -> Decimal:
        return (
            self.cached_input_per_1m if self.cached_input_per_1m is not None else self.input_per_1m
        )

    def cache_write_rate(self) -> Decimal:
        return (
            self.cache_write_input_per_1m
            if self.cache_write_input_per_1m is not None
            else self.input_per_1m
        )

    def batch_cached_rate(self) -> Decimal:
        if self.batch_cached_input_per_1m is not None:
            return self.batch_cached_input_per_1m
        if self.batch_input_per_1m is None:
            raise InvalidModelConfigError("batch input pricing is not configured")
        return self.batch_input_per_1m

    def batch_cache_write_rate(self) -> Decimal:
        if self.batch_cache_write_input_per_1m is not None:
            return self.batch_cache_write_input_per_1m
        if self.batch_input_per_1m is None:
            raise InvalidModelConfigError("batch input pricing is not configured")
        return self.batch_input_per_1m


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    provider: ProviderName
    model: str
    limits: ModelLimits
    pricing: ModelPricing
    quality: float = 1.0
    batch: BatchModelConfig | None = None
    quota_group: str | None = None
    supports_reasoning: bool | None = None
    provider_options: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}), hash=False
    )
    connection_profile: str | None = None
    connection: ConnectionBinding | None = None

    def __post_init__(self) -> None:
        require_non_empty_string(self.name, "name", error_cls=InvalidModelConfigError)
        if not isinstance(self.provider_options, Mapping):
            raise InvalidModelConfigError("provider_options must be a mapping")
        require_json_value(
            self.provider_options, "provider_options", error_cls=InvalidModelConfigError
        )
        object.__setattr__(
            self,
            "provider_options",
            cast(Mapping[str, Any], freeze_value(self.provider_options)),
        )
        require_non_empty_string(self.model, "model", error_cls=InvalidModelConfigError)
        if not isinstance(self.provider, str) or not self.provider:
            raise InvalidModelConfigError("provider must be a non-empty string")
        object.__setattr__(self, "provider", normalize_provider_name(self.provider))
        if self.connection_profile is not None:
            require_non_empty_string(
                self.connection_profile, "connection_profile", error_cls=InvalidModelConfigError
            )
            if self.connection_profile != self.connection_profile.strip():
                raise InvalidModelConfigError("connection_profile must not have outer whitespace")
        if self.connection is not None:
            if (
                not isinstance(self.connection, ConnectionBinding)
                or self.connection.provider != self.provider
            ):
                raise InvalidModelConfigError("connection must be a matching ConnectionBinding")
        if not isinstance(self.limits, ModelLimits):
            raise InvalidModelConfigError("limits must be a ModelLimits instance")
        if not isinstance(self.pricing, ModelPricing):
            raise InvalidModelConfigError("pricing must be a ModelPricing instance")
        if self.batch is not None:
            if not isinstance(self.batch, BatchModelConfig):
                raise InvalidModelConfigError("batch must be a BatchModelConfig instance or None")
            if self.pricing.batch_input_per_1m is None:
                raise InvalidModelConfigError(
                    "batch_input_per_1m is required when batch is enabled"
                )
            if self.pricing.batch_output_per_1m is None:
                raise InvalidModelConfigError(
                    "batch_output_per_1m is required when batch is enabled"
                )
        require_finite_number(
            self.quality, "quality", error_cls=InvalidModelConfigError, exclusive_minimum=0
        )
        if self.quota_group is not None:
            if not isinstance(self.quota_group, str) or not self.quota_group.strip():
                raise InvalidModelConfigError("quota_group must be a non-empty string")
            if self.quota_group != self.quota_group.strip():
                raise InvalidModelConfigError("quota_group must not have surrounding whitespace")
            object.__setattr__(self, "quota_group", self.quota_group)
        if self.supports_reasoning is not None and not isinstance(self.supports_reasoning, bool):
            raise InvalidModelConfigError("supports_reasoning must be a boolean or None")


@dataclass(frozen=True, slots=True)
class PoolPolicy:
    objective: PolicyObjective = PolicyObjective.BALANCED
    allow_splitting: bool = True
    max_parallel_subrequests: int = 32
    max_estimated_cost: Decimal | None = None
    split_strategy: SplitStrategy = SplitStrategy.FIT_ONLY
    cost_bound: CostBound = CostBound.PESSIMISTIC

    def __post_init__(self) -> None:
        if not isinstance(self.objective, PolicyObjective):
            raise InvalidPolicyError(
                "objective must be one of: balanced, cheapest, fastest, round_robin"
            )
        if not isinstance(self.allow_splitting, bool):
            raise InvalidPolicyError("allow_splitting must be a boolean")
        if not isinstance(self.split_strategy, SplitStrategy):
            raise InvalidPolicyError("split_strategy must be one of: fit_only, throughput")
        if not isinstance(self.cost_bound, CostBound):
            raise InvalidPolicyError("cost_bound must be one of: optimistic, pessimistic")
        require_positive_int(
            self.max_parallel_subrequests,
            "max_parallel_subrequests",
            error_cls=InvalidPolicyError,
        )
        if self.max_estimated_cost is not None:
            require_decimal(
                self.max_estimated_cost,
                "max_estimated_cost",
                error_cls=InvalidPolicyError,
            )
            if self.max_estimated_cost <= 0:
                raise InvalidPolicyError("max_estimated_cost must be positive")

    def enforced_cost(self, *, estimated_cost_min: Decimal, estimated_cost_max: Decimal) -> Decimal:
        return estimated_cost_min if self.cost_bound == "optimistic" else estimated_cost_max

    def violates_cost(self, estimated_cost: Decimal) -> bool:
        return self.max_estimated_cost is not None and estimated_cost > self.max_estimated_cost
