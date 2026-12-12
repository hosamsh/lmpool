from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lmpool.config import dump_pool_config, parse_pool_config
from lmpool.serialization import canonical_hash, json_value

if TYPE_CHECKING:
    from lmpool_runs.compilers import CompiledJob
    from lmpool_runs.declarative import DeclarativeJobSpec


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, StrEnum):
        return value.value
    return value


def _fingerprint(value: Any) -> str:
    return canonical_hash(_jsonable(value))


def _compiled_semantics(compiled: CompiledJob) -> Mapping[str, Any]:
    request = compiled.request
    response_format = request.response_format
    base: dict[str, Any] = {
        "messages": [
            {"role": message.role, "content": message.content} for message in request.messages
        ],
        "parts": [
            {
                "id": part.id,
                "content": part.content,
                "splittable": part.splittable,
                "metadata": _jsonable(part.metadata),
                "reduction": json_value(part.reduction),
            }
            for part in request.parts
        ],
        "splittable": request.splittable,
        "max_output_tokens": request.max_output_tokens,
        "temperature": request.temperature,
        "reasoning_effort": request.reasoning_effort,
        "output_token_expansion": json_value(request.output_token_expansion),
        "reduction": json_value(request.reduction),
        "preferences": json_value(request.preferences),
        "response_schema": _jsonable(getattr(response_format, "schema", None)),
        "validator_id": compiled.validator_id,
        "dependencies": _jsonable(compiled.dependencies),
        "dependency_inputs": _jsonable(compiled.dependency_inputs),
        "dependency_minimums": _jsonable(compiled.dependency_minimums),
        "dependency_materializer_id": compiled.dependency_materializer_id,
        "input_schemas": _jsonable(compiled.input_schemas),
        "output_schema": _jsonable(compiled.output_schema),
        "max_parallel_parts": compiled.max_parallel_parts,
    }
    if compiled.semantic_identity is not None:
        base["compiler_semantics"] = _jsonable(compiled.semantic_identity)
    if compiled.local_outputs:
        base["local_outputs"] = _jsonable(compiled.local_outputs)
    if compiled.acceptance_target is not None:
        base["acceptance_target"] = compiled.acceptance_target.document()
    if compiled.graph_input_materializer_id is not None:
        base["graph_input_materializer_id"] = compiled.graph_input_materializer_id
    return base


def _semantic_payload(
    spec: DeclarativeJobSpec,
    pool_payload: Mapping[str, Any],
    compiled: CompiledJob,
) -> Mapping[str, Any]:
    normalized_pool = _jsonable(pool_payload)
    effective_pool = (
        dump_pool_config(parse_pool_config(normalized_pool, interpolate_env=False))
        if normalized_pool
        else {}
    )
    policy_payload = {
        **(normalized_pool.get("policy") or {}),
        **effective_pool.get("policy", {}),
    }
    semantic_policy = (
        {key: value for key, value in policy_payload.items() if key != "max_estimated_cost"}
        if isinstance(policy_payload, Mapping)
        else policy_payload
    )
    result = {
        "kind": spec.kind,
        "job": _jsonable(spec.job),
        "jobs": _jsonable(spec.raw).get("jobs", {}),
        "tokenization": effective_pool.get("tokenization", {}),
        "policy": semantic_policy,
        "pool_planning": effective_pool.get("planning", {}),
        "pool_execution": effective_pool.get("execution", {}),
        "decision_defaults": effective_pool.get("decision_defaults", {}),
        "batch_execution": {
            key: value
            for key, value in effective_pool.get("batch", {}).items()
            if key != "polling_interval_seconds"
        },
        "compiled": _compiled_semantics(compiled),
    }
    if "execution" in spec.raw:
        result["execution"] = _jsonable(spec.raw["execution"])
    for name in ("failure", "resume"):
        if name in spec.raw:
            result[name] = _jsonable(spec.raw[name])
    if "configuration" in spec.raw:
        result["configuration"] = {
            key: value
            for key, value in spec.raw["configuration"].items()
            if key not in {"workspace_source", "origins"}
        }
    return result
