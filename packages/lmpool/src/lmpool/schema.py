from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Any, cast

from .config import PoolKind, TokenizationKind
from .connections import connection_binding_schema
from .model import CostBound, SplitStrategy
from .scoring import PolicyObjective

_ENV_REFERENCE: Mapping[str, Any] = {
    "type": "string",
    "pattern": r"\$\{[A-Za-z_][A-Za-z0-9_]*(?::-[^}]*)?\}",
}


def _types(base: Iterable[str], nullable: bool) -> list[str]:
    return [*base, "null"] if nullable else list(base)


def _choice(values: type[StrEnum], description: str) -> dict[str, Any]:
    return {
        "description": description,
        "anyOf": [{"enum": [item.value for item in values]}, dict(_ENV_REFERENCE)],
    }


def _text(description: str, *, nullable: bool = False) -> dict[str, Any]:
    return {"description": description, "type": _types(["string"], nullable), "minLength": 1}


def _boolean(description: str) -> dict[str, Any]:
    return {"description": description, "type": ["boolean", "string"]}


def _integer(description: str, *, nullable: bool = False) -> dict[str, Any]:
    return {
        "description": description,
        "type": _types(["integer", "string"], nullable),
        "minimum": 1,
    }


def _decimal(description: str, *, nullable: bool = False) -> dict[str, Any]:
    return {
        "description": description,
        "type": _types(["number", "string"], nullable),
        "exclusiveMinimum": 0,
    }


def _number(
    description: str,
    *,
    nullable: bool = False,
    quoted: bool = True,
    **bounds: float,
) -> dict[str, Any]:
    keywords = {
        "minimum": bounds.get("minimum"),
        "exclusiveMinimum": bounds.get("exclusive_minimum"),
        "exclusiveMaximum": bounds.get("exclusive_maximum"),
    }
    return {
        "description": description,
        "type": _types(["number", "string"] if quoted else ["number"], nullable),
        **{key: value for key, value in keywords.items() if value is not None},
    }


def _section(
    description: str,
    properties: Mapping[str, Any],
    *,
    required: tuple[str, ...] = (),
    nullable: bool = True,
    extensions: bool = True,
) -> dict[str, Any]:
    section: dict[str, Any] = {
        "description": description,
        "type": _types(["object"], nullable),
        "properties": dict(properties),
        "additionalProperties": extensions,
    }
    if required:
        section["required"] = list(required)
    return section


def _model_schema() -> dict[str, Any]:
    limits = _section(
        "Provider-facing capacity limits for this deployment.",
        {
            "context_window": _integer("Total tokens the model accepts per request."),
            "max_output_tokens": _integer("Largest output budget one request may reserve."),
            "max_parallel_requests": _integer("Concurrent in-flight requests allowed."),
            "tokens_per_minute": _integer("Token rate budget; null for none.", nullable=True),
            "requests_per_minute": _integer("Request rate budget; null for none.", nullable=True),
            "fit_margin": _number(
                "Fraction of the context window the planner leaves unused.",
                quoted=False,
                minimum=0,
                exclusive_maximum=1,
            ),
        },
        required=("context_window", "max_output_tokens", "max_parallel_requests"),
        nullable=False,
    )
    pricing = _section(
        "Prices per one million tokens; decimals may be quoted for exactness.",
        {
            "input_per_1m": _decimal("Regular input price."),
            "output_per_1m": _decimal("Output price."),
            "cached_input_per_1m": _decimal("Cached input price; null uses input.", nullable=True),
            "batch_input_per_1m": _decimal("Batch input price.", nullable=True),
            "batch_output_per_1m": _decimal("Batch output price.", nullable=True),
            "batch_cached_input_per_1m": _decimal(
                "Batch cached input price; null uses batch input.", nullable=True
            ),
            "cache_write_input_per_1m": _decimal(
                "Prompt-cache write price; null uses input.", nullable=True
            ),
            "batch_cache_write_input_per_1m": _decimal(
                "Batch prompt-cache write price; null uses batch input.", nullable=True
            ),
        },
        required=("input_per_1m", "output_per_1m"),
        nullable=False,
    )
    batch_limits = _section(
        "Provider batch limits; adapters may cap them further.",
        {
            name: _integer(description, nullable=True)
            for name, description in (
                ("max_enqueued_input_tokens", "Input tokens allowed in queued batches."),
                ("max_requests_per_batch", "Requests per provider batch."),
                ("max_input_bytes", "Encoded bytes per provider batch."),
                ("max_active_batches", "Concurrently active provider batches."),
            )
        },
        nullable=False,
    )
    return _section(
        "One deployment the pool may schedule onto.",
        {
            "name": _text("Pool-unique model name used for routing, health and accounting."),
            "provider": _text(
                "Provider identifier resolved by the provider registry, such as openai, "
                "azure_openai or anthropic."
            ),
            "model": _text("Provider model or deployment identifier sent on the wire."),
            "limits": limits,
            "pricing": pricing,
            "quality": _number("Relative quality used by scoring.", exclusive_minimum=0),
            "batch": _section(
                "Present when the deployment accepts provider batch jobs.",
                {"limits": batch_limits},
            ),
            "quota_group": _text("Shared deployment quota identity across pools.", nullable=True),
            "supports_reasoning": {
                "description": "Set false to omit reasoning effort for this deployment.",
                "type": ["boolean", "null"],
                "default": None,
            },
            "provider_options": _section(
                "Provider-specific request settings validated by the provider adapter "
                "when the pool is built, for example anthropic {effort: low}.",
                {},
            ),
            "connection_profile": _text("Selected provider connection profile.", nullable=True),
            "connection": connection_binding_schema(),
        },
        required=("name", "provider", "model", "limits", "pricing"),
        nullable=False,
    )


def pool_json_schema() -> Mapping[str, Any]:
    from dataclasses import MISSING, fields

    from .config import BatchExecutionConfig, TokenizationConfig
    from .execution.health import CircuitBreakerPolicy
    from .execution.retry import RetryPolicy
    from .model import ModelLimits, ModelPricing, PoolPolicy
    from .pool_options import DecisionDefaults, PoolExecutionConfig, PoolPlanningConfig
    from .request_options import request_options_schema
    from .serialization import json_value
    from .tracing import JobTraceConfig
    from .validation import mutable_json

    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "lmpool pool",
        "description": (
            "Declarative lmpool pool. Strings may contain ${VAR} or ${VAR:-default} "
            "references; numbers and booleans may be quoted; unknown keys are kept as "
            "extensions except in the batch block."
        ),
        "type": "object",
        "required": ["kind", "models"],
        "properties": {
            "request_defaults": mutable_json(request_options_schema()),
            "execution": PoolExecutionConfig.schema(),
            "planning": PoolPlanningConfig.schema(),
            "decision_defaults": DecisionDefaults.schema(),
            "kind": _choice(PoolKind, "Pool engine: online completions or provider batches."),
            "models": {
                "description": "Deployments the pool schedules onto.",
                "type": "array",
                "minItems": 1,
                "items": _model_schema(),
            },
            "policy": _section(
                "Scheduling and planning policy.",
                {
                    "objective": _choice(PolicyObjective, "How candidates are ranked."),
                    "allow_splitting": _boolean("Whether oversized splittable parts may split."),
                    "max_parallel_subrequests": _integer("Concurrent split subrequests."),
                    "max_estimated_cost": _decimal(
                        "Plan cost budget in currency units; null for none.", nullable=True
                    ),
                    "split_strategy": _choice(SplitStrategy, "When splitting is chosen."),
                    "cost_bound": _choice(CostBound, "Which estimate the budget checks."),
                },
            ),
            "tokenization": _section(
                "Token estimator. Built-in kinds: "
                + ", ".join(item.value for item in TokenizationKind)
                + "; other kinds resolve through tokenizer plugins, which receive the "
                "remaining keys as options.",
                {
                    "kind": _text("Estimator kind; defaults to tiktoken."),
                    "encoding": _text("tiktoken encoding name."),
                    "chars_per_token": _integer("Heuristic characters-per-token floor."),
                    "message_overhead_tokens": {"type": "integer", "minimum": 0, "default": 4},
                    "reply_overhead_tokens": {"type": "integer", "minimum": 0, "default": 3},
                },
            ),
            "trace_config": _section(
                "Job trace output.",
                {
                    "root": _text("Trace root directory."),
                    "capture_content": _boolean("Whether prompts and outputs are recorded."),
                },
            ),
            "circuit_breaker": _section(
                "Per-model health policy; null fields use defaults.",
                {
                    **{
                        name: _integer(name.replace("_", " ").capitalize() + ".", nullable=True)
                        for name in (
                            "transient_threshold",
                            "max_trips_before_eject",
                            "structural_failures_before_eject",
                            "rejects_before_eject",
                            "successes_to_close",
                        )
                    },
                    "base_cooldown_seconds": _number("First cooldown.", nullable=True, minimum=0),
                    "backoff_factor": _number("Cooldown growth.", nullable=True, minimum=1),
                    "max_cooldown_seconds": _number(
                        "Cooldown cap; at least the base.", nullable=True, minimum=0
                    ),
                    "jitter_ratio": _number(
                        "Cooldown jitter fraction.", nullable=True, minimum=0, exclusive_maximum=1
                    ),
                    "ejection_seconds": _number(
                        "Ejection lifetime; null ejects permanently.",
                        nullable=True,
                        exclusive_minimum=0,
                    ),
                },
            ),
            "retry": _section(
                "Same-candidate retry and failover policy; null fields use defaults.",
                {
                    "max_attempts": _integer("Attempts per candidate.", nullable=True),
                    "backoff_seconds": _number("Initial backoff.", nullable=True, minimum=0),
                    "allow_failover": _boolean("Whether failures move to other candidates."),
                    "backoff_multiplier": _number("Backoff growth.", nullable=True, minimum=1),
                    "max_backoff_seconds": _number(
                        "Backoff cap; null for none.", nullable=True, exclusive_minimum=0
                    ),
                    "jitter_ratio": _number(
                        "Backoff jitter fraction.", nullable=True, minimum=0, exclusive_maximum=1
                    ),
                },
            ),
            "batch": _section(
                "Batch engine polling; only valid with kind: batch.",
                {
                    "max_structural_failures": {"type": "integer", "minimum": 1, "default": 3},
                    "polling_interval_seconds": _number(
                        "Delay between polls.", quoted=False, exclusive_minimum=0
                    ),
                    "completion_timeout_seconds": _number(
                        "Direct completion deadline.", quoted=False, exclusive_minimum=0
                    ),
                    "max_transient_poll_failures": {
                        "description": "Durable ceiling on consecutive transient poll failures.",
                        "type": "integer",
                        "minimum": 1,
                    },
                },
                extensions=False,
            ),
        },
        "additionalProperties": True,
        "allOf": [
            {
                "if": {"properties": {"kind": {"const": "batch"}}},
                "then": {
                    "properties": {
                        name: False
                        for name in ("retry", "circuit_breaker", "execution", "decision_defaults")
                    }
                },
            }
        ],
    }

    def owner_defaults(properties: Mapping[str, Any], owner: Any) -> None:
        for item in fields(owner):
            if item.name not in properties:
                continue
            if item.default is not MISSING:
                properties[item.name].setdefault("default", json_value(item.default))
            elif item.default_factory is not MISSING:
                properties[item.name].setdefault("default", json_value(item.default_factory()))

    for name, owner in (
        ("policy", PoolPolicy),
        ("tokenization", TokenizationConfig),
        ("retry", RetryPolicy),
        ("circuit_breaker", CircuitBreakerPolicy),
        ("batch", BatchExecutionConfig),
        ("trace_config", JobTraceConfig),
    ):
        owner_defaults(cast(Any, schema)["properties"][name]["properties"], owner)
    model = cast(Any, schema)["properties"]["models"]["items"]["properties"]
    owner_defaults(model["limits"]["properties"], ModelLimits)
    owner_defaults(model["pricing"]["properties"], ModelPricing)
    return schema


__all__ = ["pool_json_schema"]
