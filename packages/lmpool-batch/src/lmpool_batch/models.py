from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Literal, cast

from lmpool.batch.models import ProviderBatchRef, freeze
from lmpool.config import BatchExecutionConfig
from lmpool.errors import BatchSnapshotError, BatchSnapshotVersionError
from lmpool.model import ModelLimits, ModelPricing, ModelSpec
from lmpool.planning.explanation import CostForecast
from lmpool.response import CompletionItem, CompletionResponse, Usage
from lmpool.telemetry import sanitize_finish_reason, sanitize_reasoning_tokens

__all__ = [
    "SCHEMA_VERSION",
    "AcceptedBatchResult",
    "BatchAttempt",
    "BatchJobSnapshot",
    "BatchJobStatus",
    "BatchPlanPreview",
    "BatchUnitState",
    "BatchUnitStatus",
    "batch_model_view",
]

SCHEMA_VERSION = 3
BatchJobStatus = Literal[
    "submitted",
    "running",
    "completed",
    "failed",
    "cancel_requested",
    "cancelling",
    "cancelled",
]
BatchUnitStatus = Literal[
    "pending",
    "submitted",
    "accepted",
    "retryable",
    "exhausted",
    "cancelled",
]


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    raise BatchSnapshotError(
        f"batch snapshot metadata contains unsupported value {type(value).__name__}"
    )


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise BatchSnapshotError(f"{label} must be a mapping")
    return cast(Mapping[str, Any], value)


@dataclass(frozen=True, slots=True)
class BatchAttempt:
    model_name: str
    submission_key: str
    custom_id: str
    status: str
    usage: Usage = field(default_factory=Usage)
    cost: Decimal = Decimal("0")
    error: str | None = None
    requested_output_tokens: int | None = None
    finish_reason: str | None = None
    reasoning_tokens: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "finish_reason", sanitize_finish_reason(self.finish_reason))
        object.__setattr__(
            self, "reasoning_tokens", sanitize_reasoning_tokens(self.reasoning_tokens)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "submission_key": self.submission_key,
            "custom_id": self.custom_id,
            "status": self.status,
            "usage": _usage_to_dict(self.usage),
            "cost": str(self.cost),
            "error": self.error,
            "requested_output_tokens": self.requested_output_tokens,
            "finish_reason": self.finish_reason,
            "reasoning_tokens": self.reasoning_tokens,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BatchAttempt:
        return cls(
            model_name=str(value["model_name"]),
            submission_key=str(value["submission_key"]),
            custom_id=str(value["custom_id"]),
            status=str(value["status"]),
            usage=_usage_from_dict(_mapping(value.get("usage", {}), "attempt usage")),
            cost=Decimal(str(value.get("cost", "0"))),
            error=_optional_str(value.get("error")),
            requested_output_tokens=value.get("requested_output_tokens"),
            finish_reason=value.get("finish_reason"),
            reasoning_tokens=value.get("reasoning_tokens"),
        )


@dataclass(frozen=True, slots=True)
class AcceptedBatchResult:
    content: str
    usage: Usage
    cost: Decimal
    provider_model: str
    raw_metadata: Mapping[str, Any] = field(default_factory=freeze)

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_metadata", freeze(self.raw_metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "usage": _usage_to_dict(self.usage),
            "cost": str(self.cost),
            "provider_model": self.provider_model,
            "raw_metadata": _json_value(self.raw_metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AcceptedBatchResult:
        return cls(
            content=str(value["content"]),
            usage=_usage_from_dict(_mapping(value["usage"], "result usage")),
            cost=Decimal(str(value["cost"])),
            provider_model=str(value["provider_model"]),
            raw_metadata=_mapping(value.get("raw_metadata", {}), "result metadata"),
        )


@dataclass(frozen=True, slots=True)
class BatchUnitState:
    unit_id: str
    status: BatchUnitStatus
    candidate_models: tuple[str, ...]
    next_candidate: int = 0
    attempts: tuple[BatchAttempt, ...] = ()
    accepted: AcceptedBatchResult | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "status": self.status,
            "candidate_models": list(self.candidate_models),
            "next_candidate": self.next_candidate,
            "attempts": [item.to_dict() for item in self.attempts],
            "accepted": None if self.accepted is None else self.accepted.to_dict(),
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BatchUnitState:
        accepted = value.get("accepted")
        return cls(
            unit_id=str(value["unit_id"]),
            status=cast(BatchUnitStatus, str(value["status"])),
            candidate_models=tuple(str(item) for item in value["candidate_models"]),
            next_candidate=int(value.get("next_candidate", 0)),
            attempts=tuple(
                BatchAttempt.from_dict(_mapping(item, "attempt"))
                for item in value.get("attempts", ())
            ),
            accepted=None
            if accepted is None
            else AcceptedBatchResult.from_dict(_mapping(accepted, "accepted result")),
            last_error=_optional_str(value.get("last_error")),
        )


@dataclass(frozen=True, slots=True)
class BatchPlanPreview:
    plan: Any
    selected_models: tuple[str, ...]
    excluded_models: Mapping[str, str]
    expected_provider_batches: int
    dependency_depth: int
    estimated_cost_min: Decimal
    estimated_cost_max: Decimal
    forecast: CostForecast | None = None
    tokenization_basis: str = "unknown"

    @property
    def estimated_cost_cold_max(self) -> Decimal:
        return self.estimated_cost_max

    @property
    def estimated_cost_warm_max(self) -> Decimal:
        return self.plan.estimated_cost_warm_max

    def __post_init__(self) -> None:
        object.__setattr__(self, "excluded_models", freeze(self.excluded_models))

    def __str__(self) -> str:
        forecast = (
            "expected unavailable (confidence: none)"
            if self.forecast is None
            else f"{self.forecast.expected_cost} expected "
            f"({self.forecast.confidence.value}, n={self.forecast.sample_count})"
        )
        return (
            "Batch plan preview\n"
            f"Tokenization: {self.tokenization_basis}\n"
            f"Estimated cost: {self.estimated_cost_cold_max} cold maximum · "
            f"{self.estimated_cost_warm_max} warm maximum · {forecast}\n"
            f"Provider batches: {self.expected_provider_batches} · "
            f"dependency depth: {self.dependency_depth}"
        )


@dataclass(frozen=True, slots=True)
class BatchJobSnapshot:
    schema_version: int
    id: str
    status: BatchJobStatus
    request: Mapping[str, Any]
    pool_fingerprint: str
    plan_fingerprint: str
    selected_models: tuple[str, ...]
    plan: Mapping[str, Any]
    units: tuple[BatchUnitState, ...]
    provider_batches: tuple[ProviderBatchRef, ...]
    validator_id: str | None
    trace_id: str
    created_at: str
    updated_at: str
    execution: BatchExecutionConfig = field(default_factory=BatchExecutionConfig)
    terminal_at: str | None = None
    cancellation_requested: bool = False
    cancellation_errors: Mapping[str, str] = field(default_factory=freeze)
    response: CompletionResponse | None = None
    extra: Mapping[str, Any] = field(default_factory=freeze)

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise BatchSnapshotVersionError(
                f"unsupported batch snapshot version {self.schema_version}; "
                f"expected {SCHEMA_VERSION}"
            )
        object.__setattr__(self, "request", freeze(self.request))
        object.__setattr__(self, "plan", freeze(self.plan))
        object.__setattr__(self, "selected_models", tuple(self.selected_models))
        object.__setattr__(self, "units", tuple(self.units))
        object.__setattr__(self, "provider_batches", tuple(self.provider_batches))
        object.__setattr__(
            self, "cancellation_errors", MappingProxyType(dict(self.cancellation_errors))
        )
        object.__setattr__(self, "extra", freeze(self.extra))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "status": self.status,
            "request": dict(self.request),
            "pool_fingerprint": self.pool_fingerprint,
            "plan_fingerprint": self.plan_fingerprint,
            "selected_models": list(self.selected_models),
            "plan": dict(self.plan),
            "units": [unit.to_dict() for unit in self.units],
            "provider_batches": [ref.to_dict() for ref in self.provider_batches],
            "validator_id": self.validator_id,
            "trace_id": self.trace_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "execution": {
                item.name: getattr(self.execution, item.name) for item in fields(self.execution)
            },
            "terminal_at": self.terminal_at,
            "cancellation_requested": self.cancellation_requested,
            "cancellation_errors": dict(self.cancellation_errors),
            "response": None if self.response is None else _response_to_dict(self.response),
            "extra": dict(self.extra),
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=None if indent else (",", ":"), indent=indent
        )

    @classmethod
    def from_json(cls, value: str) -> BatchJobSnapshot:
        try:
            payload = json.loads(value)
        except (TypeError, json.JSONDecodeError) as exc:
            raise BatchSnapshotError(f"invalid batch snapshot JSON: {exc}") from exc
        return cls.from_dict(_mapping(payload, "snapshot"))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BatchJobSnapshot:
        required = {
            "schema_version",
            "id",
            "status",
            "request",
            "pool_fingerprint",
            "plan_fingerprint",
            "selected_models",
            "plan",
            "units",
            "provider_batches",
            "trace_id",
            "created_at",
            "updated_at",
            "execution",
        }
        missing = sorted(required.difference(value))
        if missing:
            raise BatchSnapshotError("batch snapshot is missing fields: " + ", ".join(missing))
        known = required | {
            "validator_id",
            "terminal_at",
            "cancellation_requested",
            "cancellation_errors",
            "response",
            "extra",
        }
        extra = dict(_mapping(value.get("extra", {}), "snapshot extra"))
        extra.update({key: item for key, item in value.items() if key not in known})
        response = value.get("response")
        try:
            return cls(
                schema_version=int(value["schema_version"]),
                id=str(value["id"]),
                status=cast(BatchJobStatus, str(value["status"])),
                request=_mapping(value["request"], "request"),
                pool_fingerprint=str(value["pool_fingerprint"]),
                plan_fingerprint=str(value["plan_fingerprint"]),
                selected_models=tuple(str(item) for item in value["selected_models"]),
                plan=_mapping(value["plan"], "plan"),
                units=tuple(
                    BatchUnitState.from_dict(_mapping(item, "unit")) for item in value["units"]
                ),
                provider_batches=tuple(
                    ProviderBatchRef.from_dict(_mapping(item, "provider ref"))
                    for item in value["provider_batches"]
                ),
                validator_id=_optional_str(value.get("validator_id")),
                trace_id=str(value["trace_id"]),
                created_at=str(value["created_at"]),
                updated_at=str(value["updated_at"]),
                execution=BatchExecutionConfig(
                    **_mapping(value["execution"], "snapshot execution")
                ),
                terminal_at=_optional_str(value.get("terminal_at")),
                cancellation_requested=bool(value.get("cancellation_requested", False)),
                cancellation_errors={
                    str(k): str(v)
                    for k, v in _mapping(
                        value.get("cancellation_errors", {}), "cancellation errors"
                    ).items()
                },
                response=None
                if response is None
                else _response_from_dict(_mapping(response, "response")),
                extra=extra,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BatchSnapshotError(f"invalid batch snapshot: {exc}") from exc


def _usage_to_dict(value: Usage) -> dict[str, int]:
    return {
        "input_tokens": value.input_tokens,
        "output_tokens": value.output_tokens,
        "cached_input_tokens": value.cached_input_tokens,
        "cache_write_input_tokens": value.cache_write_input_tokens,
    }


def _usage_from_dict(value: Mapping[str, Any]) -> Usage:
    return Usage(
        input_tokens=int(value.get("input_tokens", 0)),
        output_tokens=int(value.get("output_tokens", 0)),
        cached_input_tokens=int(value.get("cached_input_tokens", 0)),
        cache_write_input_tokens=int(value.get("cache_write_input_tokens", 0)),
    )


def _response_to_dict(value: CompletionResponse) -> dict[str, Any]:
    return {
        "content": value.content,
        "items": {
            key: {
                "content": item.content,
                "usage": _usage_to_dict(item.usage),
                "cost": str(item.cost),
                "model_names": list(item.model_names),
                "metadata": _json_value(item.metadata),
            }
            for key, item in value.items.items()
        },
        "usage": _usage_to_dict(value.usage),
        "cost": str(value.cost),
        "model_names": list(value.model_names),
        "metadata": _json_value(value.metadata),
    }


def _response_from_dict(value: Mapping[str, Any]) -> CompletionResponse:
    items_value = _mapping(value.get("items", {}), "response items")
    items = {
        str(key): CompletionItem(
            content=str(_mapping(item, "response item")["content"]),
            usage=_usage_from_dict(
                _mapping(_mapping(item, "response item")["usage"], "item usage")
            ),
            cost=Decimal(str(_mapping(item, "response item")["cost"])),
            model_names=tuple(
                str(name) for name in _mapping(item, "response item").get("model_names", ())
            ),
            metadata=_mapping(_mapping(item, "response item").get("metadata", {}), "item metadata"),
        )
        for key, item in items_value.items()
    }
    return CompletionResponse(
        content=_optional_str(value.get("content")),
        items=items,
        usage=_usage_from_dict(_mapping(value.get("usage", {}), "response usage")),
        cost=Decimal(str(value.get("cost", "0"))),
        model_names=tuple(str(item) for item in value.get("model_names", ())),
        metadata=_mapping(value.get("metadata", {}), "response metadata"),
    )


def batch_model_view(model: ModelSpec) -> ModelSpec:
    pricing = model.pricing
    assert pricing.batch_input_per_1m is not None
    assert pricing.batch_output_per_1m is not None
    return replace(
        model,
        limits=ModelLimits(
            context_window=model.limits.context_window,
            max_output_tokens=model.limits.max_output_tokens,
            max_parallel_requests=1,
            fit_margin=model.limits.fit_margin,
        ),
        pricing=ModelPricing(
            input_per_1m=pricing.batch_input_per_1m,
            output_per_1m=pricing.batch_output_per_1m,
            cached_input_per_1m=pricing.batch_cached_rate(),
            batch_input_per_1m=pricing.batch_input_per_1m,
            batch_output_per_1m=pricing.batch_output_per_1m,
            batch_cached_input_per_1m=pricing.batch_cached_rate(),
            cache_write_input_per_1m=pricing.batch_cache_write_rate(),
            batch_cache_write_input_per_1m=pricing.batch_cache_write_rate(),
        ),
    )
