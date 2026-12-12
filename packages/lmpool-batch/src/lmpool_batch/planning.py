from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from decimal import Decimal
from typing import Any, cast

from lmpool.batch.protocol import BatchBackend, BatchItem
from lmpool.errors import BatchPlanningError, NoBatchCapableModelsError, NonBatchablePoolError
from lmpool.model import BatchLimits, ModelSpec, PoolPolicy
from lmpool.planning.plan import ExecutionPlan, ReduceUnit, WorkUnit
from lmpool.planning.planner import Planner
from lmpool.pool_options import PoolPlanningConfig
from lmpool.reduction import ReductionOptions
from lmpool.request import (
    CompletionRequest,
    Message,
    OutputTokenExpansion,
    Part,
    RequestPreferences,
)
from lmpool.serialization import canonical_hash, json_value
from lmpool.structured import StructuredOutputSpec

from lmpool_batch.configuration import validate_request_options
from lmpool_batch.models import BatchPlanPreview, batch_model_view

_DEFAULT_REQUESTS = 50_000
_DEFAULT_BYTES = 200_000_000


def batch_models(
    models: Sequence[ModelSpec], backends: Mapping[str, object]
) -> tuple[tuple[ModelSpec, ...], dict[str, str]]:
    eligible: list[ModelSpec] = []
    rejected: dict[str, str] = {}
    for model in models:
        backend = backends.get(model.name, backends.get(model.provider))
        reason: str | None = None
        if model.batch is None:
            reason = "batch_not_enabled"
        elif not isinstance(backend, BatchBackend):
            reason = "backend_does_not_implement_batch"
        if reason is None:
            eligible.append(model)
        else:
            rejected[model.name] = reason
    if not eligible:
        raise NoBatchCapableModelsError("pool has no batch-capable models")
    if rejected:
        details = ", ".join(f"{name} ({reason})" for name, reason in rejected.items())
        raise NonBatchablePoolError(f"pool contains non-batchable models: {details}")
    return tuple(eligible), rejected


def make_plan(
    models: Sequence[ModelSpec],
    policy: PoolPolicy,
    request: CompletionRequest,
    estimator: object,
    planning: PoolPlanningConfig | None = None,
) -> ExecutionPlan:
    try:
        return Planner(
            models=tuple(batch_model_view(model) for model in models),
            policy=policy,
            estimator=cast(Any, estimator),
            planning=planning or PoolPlanningConfig(),
        ).plan(request)
    except Exception as exc:
        raise BatchPlanningError(f"batch planning failed: {exc}") from exc


def plan_dict(plan: ExecutionPlan) -> dict[str, Any]:
    def unit_value(unit: WorkUnit | ReduceUnit) -> dict[str, Any]:
        return {
            "id": unit.id,
            "kind": unit.kind,
            "part_id": unit.part_id,
            "dependencies": list(unit.chunk_unit_ids) if isinstance(unit, ReduceUnit) else [],
            "candidate_models": [item.model_name for item in unit.candidate_assignments],
            "input_tokens": unit.input_tokens,
        }

    return {
        "units": [unit_value(unit) for unit in (*plan.work_units, *plan.reduce_units)],
        "estimated_cost_min": str(plan.estimated_cost_min),
        "estimated_cost_max": str(plan.estimated_cost_max),
    }


def _stage_levels(plan: ExecutionPlan) -> dict[str, int]:
    levels: dict[str, int] = {unit.id: 1 for unit in plan.work_units}
    for unit in plan.reduce_units:
        levels[unit.id] = 1 + max((levels[item] for item in unit.chunk_unit_ids), default=0)
    return levels


def dependency_depth(plan: ExecutionPlan) -> int:
    return max(_stage_levels(plan).values(), default=0)


def pool_fingerprint(models: Sequence[ModelSpec], policy: PoolPolicy) -> str:
    values = []
    for model in models:
        values.append(
            {
                "name": model.name,
                "provider": model.provider,
                "model": model.model,
                "limits": asdict(model.limits),
                "pricing": {
                    key: None if value is None else str(value)
                    for key, value in asdict(model.pricing).items()
                },
                "quality": model.quality,
                "supports_reasoning": model.supports_reasoning,
                "provider_options": _mutable(model.provider_options),
                "batch": None if model.batch is None else asdict(model.batch),
                "connection": None
                if model.connection is None
                else model.connection.to_config_dict(),
            }
        )
    return canonical_hash(
        {
            "models": values,
            "policy": {
                key: str(value) if isinstance(value, Decimal) else value
                for key, value in asdict(policy).items()
            },
        }
    )


def request_to_dict(request: CompletionRequest) -> dict[str, Any]:
    response_format: object = None
    if request.response_format is not None:
        if isinstance(request.response_format, type):
            raise BatchPlanningError(
                "durable batch snapshots cannot serialize a response_format Python type; "
                "use StructuredOutputSpec"
            )
        if isinstance(request.response_format, StructuredOutputSpec):
            if request.response_format.parser is not None:
                raise BatchPlanningError(
                    "durable batch snapshots cannot serialize a structured-output parser callback"
                )
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.response_format.name,
                    "schema": _mutable(request.response_format.schema),
                    "strict": request.response_format.strict,
                },
            }
        else:
            response_format = _mutable(request.response_format)
    return {
        "messages": [{"role": item.role, "content": item.content} for item in request.messages],
        "parts": [
            {
                "id": item.id,
                "content": item.content,
                "splittable": item.splittable,
                "metadata": _mutable(item.metadata),
                "reduction": json_value(item.reduction),
            }
            for item in request.parts
        ],
        "splittable": request.splittable,
        "response_format": response_format,
        "max_output_tokens": request.max_output_tokens,
        "temperature": request.temperature,
        "reasoning_effort": request.reasoning_effort,
        "output_token_expansion": json_value(request.output_token_expansion),
        "reduction": json_value(request.reduction),
        "metadata": _mutable(request.metadata),
        "preferences": {
            "preferred_model_names": list(request.preferences.preferred_model_names),
            "timeout_seconds": request.preferences.timeout_seconds,
            "stream_transport": request.preferences.stream_transport,
            "first_chunk_timeout_seconds": request.preferences.first_chunk_timeout_seconds,
            "metadata": _mutable(request.preferences.metadata),
        },
    }


def request_from_dict(value: Mapping[str, Any]) -> CompletionRequest:
    preferences = cast(Mapping[str, Any], value.get("preferences", {}))
    return CompletionRequest(
        messages=tuple(
            Message(role=item["role"], content=str(item["content"]))
            for item in cast(Sequence[Mapping[str, Any]], value["messages"])
        ),
        parts=tuple(
            Part(
                id=str(item["id"]),
                content=str(item["content"]),
                splittable=cast(bool | None, item.get("splittable")),
                metadata=cast(Mapping[str, Any], item.get("metadata", {})),
                reduction=None
                if item.get("reduction") is None
                else ReductionOptions.from_mapping(item["reduction"]),
            )
            for item in cast(Sequence[Mapping[str, Any]], value["parts"])
        ),
        splittable=bool(value.get("splittable", False)),
        response_format=cast(Any, value.get("response_format")),
        max_output_tokens=cast(int | None, value.get("max_output_tokens")),
        temperature=cast(float | None, value.get("temperature")),
        reasoning_effort=value.get("reasoning_effort"),
        output_token_expansion=OutputTokenExpansion(**value["output_token_expansion"]),
        reduction=None
        if value.get("reduction") is None
        else ReductionOptions.from_mapping(value["reduction"]),
        metadata=cast(Mapping[str, Any], value.get("metadata", {})),
        preferences=RequestPreferences(
            preferred_model_names=cast(Sequence[str], preferences.get("preferred_model_names", ())),
            timeout_seconds=cast(float | None, preferences.get("timeout_seconds")),
            stream_transport=preferences.get("stream_transport", False),
            first_chunk_timeout_seconds=preferences.get("first_chunk_timeout_seconds"),
            metadata=cast(Mapping[str, Any], preferences.get("metadata", {})),
        ),
    )


def explain(pool: Any, request: CompletionRequest) -> BatchPlanPreview:
    validate_request_options(request.options)
    models, rejected = batch_models(pool.models, pool.backends)
    plan = make_plan(models, pool.policy, request, pool.estimator, pool.planner.planning)
    initial_groups = {
        (model.provider, model.name)
        for unit in plan.work_units
        for model in models
        if unit.candidate_assignments and unit.candidate_assignments[0].model_name == model.name
    }
    return BatchPlanPreview(
        plan=plan,
        selected_models=tuple(model.name for model in models),
        excluded_models=rejected,
        expected_provider_batches=max(1, len(initial_groups)),
        dependency_depth=dependency_depth(plan),
        estimated_cost_min=plan.estimated_cost_min,
        estimated_cost_max=plan.estimated_cost_max,
    )


def _shard(items: Sequence[BatchItem], limits: BatchLimits) -> tuple[tuple[BatchItem, ...], ...]:
    max_requests = limits.max_requests_per_batch or _DEFAULT_REQUESTS
    max_bytes = limits.max_input_bytes or _DEFAULT_BYTES
    max_tokens = limits.max_enqueued_input_tokens
    shards: list[tuple[BatchItem, ...]] = []
    current: list[BatchItem] = []
    size = 0
    tokens = 0
    for item in items:
        line_size = item.wire_bytes
        if line_size > max_bytes:
            raise BatchPlanningError(f"batch item {item.custom_id!r} exceeds max_input_bytes")
        if max_tokens is not None and item.estimated_input_tokens > max_tokens:
            raise BatchPlanningError(
                f"batch item {item.custom_id!r} has {item.estimated_input_tokens} estimated input "
                f"tokens, exceeding max_enqueued_input_tokens={max_tokens}"
            )
        if current and (
            len(current) >= max_requests
            or size + line_size > max_bytes
            or (max_tokens is not None and tokens + item.estimated_input_tokens > max_tokens)
        ):
            shards.append(tuple(current))
            current = []
            size = 0
            tokens = 0
        current.append(item)
        size += line_size
        tokens += item.estimated_input_tokens
    if current:
        shards.append(tuple(current))
    return tuple(shards)


def _custom_id(job_id: str, unit_id: str, attempt: int) -> str:
    return f"lmpool-{canonical_hash([job_id, unit_id, attempt])[:32]}"


def _batch_cost(model: ModelSpec, usage: Any) -> Decimal:
    pricing = model.pricing
    cache_tokens = usage.cached_input_tokens + usage.cache_write_input_tokens
    regular = max(0, usage.input_tokens - cache_tokens)
    assert pricing.batch_input_per_1m is not None and pricing.batch_output_per_1m is not None
    return (
        Decimal(regular) * pricing.batch_input_per_1m
        + Decimal(usage.cached_input_tokens) * pricing.batch_cached_rate()
        + Decimal(usage.cache_write_input_tokens) * pricing.batch_cache_write_rate()
        + Decimal(usage.output_tokens) * pricing.batch_output_per_1m
    ) / Decimal(1_000_000)


def _mutable(value: object) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _mutable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_mutable(item) for item in value]
    return value
