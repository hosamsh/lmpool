from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .providers import ProviderRegistry

from .documents import DEFAULT_DOCUMENT_LIMITS, DocumentLimits, load_document, validate_document
from .errors import (
    ConfigurationError,
    InvalidModelConfigError,
    InvalidPolicyError,
    NoModelsConfiguredError,
)
from .execution.health import CircuitBreakerPolicy
from .execution.retry import RetryPolicy
from .logging import get_logger
from .model import (
    BatchLimits,
    BatchModelConfig,
    CostBound,
    ModelLimits,
    ModelPricing,
    ModelSpec,
    PoolPolicy,
    ProviderName,
    SplitStrategy,
    normalize_provider_name,
)
from .pool_options import DecisionDefaults, PoolExecutionConfig, PoolPlanningConfig
from .request_options import RequestOptions
from .scoring import PolicyObjective
from .tracing import JobTraceConfig
from .validation import (
    mutable_json,
    require_finite_number,
    require_non_empty_string,
    require_positive_int,
)

_ENV_PATTERN = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}")

_logger = get_logger("config")


def load_dotenv(path: str | Path = ".env", *, override: bool = False) -> tuple[str, ...]:
    env_path = Path(path)
    if not env_path.is_file():
        return ()
    applied: list[str] = []
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, separator, value = line.partition("=")
        name = name.strip()
        if not separator or not name:
            continue
        if not override and name in os.environ:
            continue
        os.environ[name] = _strip_dotenv_value(value.strip())
        applied.append(name)
    if applied:
        _logger.debug("lmpool.config.dotenv_loaded", extra={"count": len(applied)})
    return tuple(applied)


def _strip_dotenv_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


class PoolKind(StrEnum):
    ONLINE = "online"
    BATCH = "batch"


class TokenizationKind(StrEnum):
    TIKTOKEN = "tiktoken"
    HEURISTIC = "heuristic"


@dataclass(frozen=True, slots=True)
class TokenizationConfig:
    kind: str = TokenizationKind.TIKTOKEN
    encoding: str = "o200k_base"
    chars_per_token: int = 4
    message_overhead_tokens: int = 4
    reply_overhead_tokens: int = 3
    options: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        require_non_empty_string(self.kind, "tokenization.kind", error_cls=ConfigurationError)
        require_non_empty_string(
            self.encoding, "tokenization.encoding", error_cls=ConfigurationError
        )
        require_positive_int(
            self.chars_per_token, "tokenization.chars_per_token", error_cls=ConfigurationError
        )
        for name in ("message_overhead_tokens", "reply_overhead_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ConfigurationError(f"tokenization.{name} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class BatchExecutionConfig:
    polling_interval_seconds: float = 30.0
    completion_timeout_seconds: float = 86400.0
    max_transient_poll_failures: int = 100
    max_structural_failures: int = 3

    def __post_init__(self) -> None:
        for name in ("polling_interval_seconds", "completion_timeout_seconds"):
            value = getattr(self, name)
            require_finite_number(
                value, f"batch.{name}", error_cls=ConfigurationError, exclusive_minimum=0
            )
            object.__setattr__(self, name, float(value))
        require_positive_int(
            self.max_transient_poll_failures,
            "batch.max_transient_poll_failures",
            error_cls=ConfigurationError,
        )
        require_positive_int(
            self.max_structural_failures,
            "batch.max_structural_failures",
            error_cls=ConfigurationError,
        )


@dataclass(frozen=True, slots=True)
class PoolConfig:
    kind: PoolKind
    models: tuple[ModelSpec, ...]
    policy: PoolPolicy
    tokenization: TokenizationConfig = TokenizationConfig()
    trace_config: JobTraceConfig | None = None
    circuit_breaker: CircuitBreakerPolicy | None = None
    retry: RetryPolicy | None = None
    batch: BatchExecutionConfig | None = None
    request_defaults: RequestOptions = field(default_factory=RequestOptions)
    execution: PoolExecutionConfig = field(default_factory=PoolExecutionConfig)
    planning: PoolPlanningConfig = field(default_factory=PoolPlanningConfig)
    decision_defaults: DecisionDefaults = field(default_factory=DecisionDefaults)
    raw: Mapping[str, Any] = field(repr=False, default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.request_defaults, RequestOptions):
            raise ConfigurationError("request_defaults must be RequestOptions")
        if self.kind is PoolKind.BATCH and (
            self.retry is not None
            or self.circuit_breaker is not None
            or self.execution != PoolExecutionConfig()
            or self.decision_defaults != DecisionDefaults()
        ):
            raise ConfigurationError(
                "batch pools do not consume online retry, circuit_breaker, "
                "execution or decision_defaults"
            )
        if "request_defaults" in self.raw:
            authored = RequestOptions.from_mapping(self.raw["request_defaults"])
            if authored != self.request_defaults:
                raise ConfigurationError(
                    "raw.request_defaults disagrees with typed request_defaults"
                )


def resolve_pool_connections(
    config: PoolConfig,
    *,
    registry: ProviderRegistry,
    env: Mapping[str, str],
    profiles: Mapping[str, Any] | None = None,
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
) -> PoolConfig:
    from dataclasses import replace

    from .connections import resolve_model_connections

    bound = replace(
        config,
        models=resolve_model_connections(
            config.models, registry=registry, env=env, profiles=profiles, limits=limits
        ),
    )
    payload = dump_pool_config(bound)
    validate_document(payload, source="resolved pool connections", limits=limits)
    return parse_pool_config(payload, interpolate_env=False)


def load_pool_config(
    path: str | Path,
    *,
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
    env: Mapping[str, str] | None = None,
) -> PoolConfig:
    config_path = Path(path)
    payload = load_document(config_path, limits=limits)
    return parse_pool_config(payload, source=f"pool config {config_path}", env=env)


def parse_pool_config(
    payload: object,
    *,
    source: str = "pool config",
    env: Mapping[str, str] | None = None,
    interpolate_env: bool = True,
) -> PoolConfig:
    if payload is None:
        raise ConfigurationError(f"{source} is empty")

    interpolation_payload = (
        {key: value for key, value in payload.items() if key != "request_defaults"}
        if isinstance(payload, Mapping) and "request_defaults" in payload
        else payload
    )
    captured_connections: dict[int, Any] = {}
    if interpolate_env and isinstance(interpolation_payload, Mapping):
        models = cast(Mapping[str, Any], interpolation_payload).get("models")
        if isinstance(models, (list, tuple)):
            captured_connections = {
                index: model["connection"]
                for index, model in enumerate(models)
                if isinstance(model, Mapping) and "connection" in model
            }
            interpolation_payload = {
                **interpolation_payload,
                "models": [
                    {key: item for key, item in model.items() if key != "connection"}
                    if isinstance(model, Mapping)
                    else model
                    for model in models
                ],
            }
    resolved_payload = (
        interpolate_value(interpolation_payload, source, env=env)
        if interpolate_env
        else interpolation_payload
    )
    document = _expect_mapping(resolved_payload, source)
    if captured_connections:
        document = {
            **document,
            "models": [
                {**model, "connection": captured_connections[index]}
                if index in captured_connections
                else model
                for index, model in enumerate(document["models"])
            ],
        }
    if isinstance(payload, Mapping) and "request_defaults" in payload:
        from .request_options import resolve_request_options

        authored = _expect_mapping(payload, source)
        options = (
            resolve_request_options(
                authored["request_defaults"],
                env=dict(os.environ if env is None else env),
                path=f"{source}.request_defaults",
            )
            if interpolate_env
            else RequestOptions.from_mapping(authored["request_defaults"])
        )
        options.require_supported()
        document = {**document, "request_defaults": options.to_config_dict()}
    kind = _parse_enum(PoolKind, document.get("kind"), "kind")
    models_value = document.get("models")
    if models_value is None:
        raise ConfigurationError(f"{source} must define models")

    models = tuple(
        _parse_model_spec(entry, f"models[{index}]")
        for index, entry in enumerate(_expect_sequence(models_value, "models"))
    )
    if not models:
        raise NoModelsConfiguredError(f"{source} must define at least one model")

    policy_value = document.get("policy")
    policy = PoolPolicy() if policy_value is None else _parse_policy(policy_value, "policy")

    trace_value = document.get("trace_config")
    trace_config = None if trace_value is None else _parse_trace_config(trace_value, "trace_config")

    breaker_value = document.get("circuit_breaker")
    circuit_breaker = (
        None if breaker_value is None else _parse_circuit_breaker(breaker_value, "circuit_breaker")
    )

    retry_value = document.get("retry")
    retry = None if retry_value is None else _parse_retry_policy(retry_value, "retry")

    tokenization = _parse_tokenization(document.get("tokenization"), "tokenization")
    batch_execution = _parse_batch_execution(document.get("batch"), kind)
    if kind is PoolKind.BATCH:
        for name in ("retry", "circuit_breaker", "execution", "decision_defaults"):
            if name in document:
                raise ConfigurationError(f"{name} is not supported by batch pools")
    return PoolConfig(
        kind=kind,
        models=models,
        policy=policy,
        tokenization=tokenization,
        trace_config=trace_config,
        circuit_breaker=circuit_breaker,
        retry=retry,
        batch=batch_execution,
        execution=PoolExecutionConfig.from_mapping(document.get("execution", {})),
        planning=PoolPlanningConfig.from_mapping(document.get("planning", {})),
        decision_defaults=DecisionDefaults.from_mapping(document.get("decision_defaults", {})),
        request_defaults=RequestOptions.from_mapping(document.get("request_defaults", {})),
        raw=_freeze_mapping(document),
    )


_POOL_CONFIG_TYPED_KEYS = frozenset(
    {
        "kind",
        "models",
        "policy",
        "tokenization",
        "trace_config",
        "circuit_breaker",
        "retry",
        "batch",
        "request_defaults",
        "execution",
        "planning",
        "decision_defaults",
    }
)


def validate_pool_consumption(config: PoolConfig) -> None:
    from .schema import pool_json_schema

    config.request_defaults.require_supported(path="request_defaults")
    config.execution.require_supported()
    config.planning.require_supported()
    config.decision_defaults.require_supported()

    def check(value: Any, schema: Mapping[str, Any], path: str) -> None:
        if isinstance(value, Mapping):
            properties = schema.get("properties", {})
            for name, item in value.items():
                if name in {"metadata", "extensions"}:
                    _expect_mapping(item, f"{path}.{name}")
                    continue
                if name in {"provider_options", "connection"}:
                    continue
                if path == "pool.tokenization" and config.tokenization.kind not in {
                    TokenizationKind.TIKTOKEN,
                    TokenizationKind.HEURISTIC,
                }:
                    continue
                if name not in properties:
                    raise ConfigurationError(
                        f"{path}.{name} has no implemented configuration consumer"
                    )
                child = properties[name]
                if isinstance(child, Mapping):
                    check(item, child, f"{path}.{name}")
        elif isinstance(value, (tuple, list)) and isinstance(schema.get("items"), Mapping):
            for index, item in enumerate(value):
                check(item, schema["items"], f"{path}[{index}]")

    check(dump_pool_config(config), pool_json_schema(), "pool")


def pool_default_fields(kind: PoolKind | None = None) -> tuple[str, ...]:
    common = ("policy", "tokenization", "trace_config", "request_defaults", "planning")
    if kind is PoolKind.ONLINE:
        return (*common, "retry", "circuit_breaker", "execution", "decision_defaults")
    if kind is PoolKind.BATCH:
        return (*common, "batch")
    if kind is not None:
        raise ConfigurationError("pool default kind must be online or batch")
    return common


def validate_pool_defaults(
    value: object, *, kind: PoolKind | None = None, source: str = "pool defaults"
) -> Mapping[str, Any]:
    from .request_options import RequestOptions

    document = _expect_mapping(value, source)
    allowed = pool_default_fields(kind)
    for name, item in document.items():
        path = f"{source}.{name}"
        if name not in allowed:
            raise ConfigurationError(
                f"{path} is not supported in this pool defaults scope; "
                "put online-only controls in pool_defaults.kinds.online"
            )
        if name == "request_defaults":
            RequestOptions.from_mapping(item, path=path).require_supported(path=path)
        elif name == "tokenization":
            _parse_tokenization(item, path)
        elif name in {"execution", "planning", "decision_defaults"}:
            {
                "execution": PoolExecutionConfig,
                "planning": PoolPlanningConfig,
                "decision_defaults": DecisionDefaults,
            }[name].from_mapping(item)
        elif item is not None:
            if name == "policy":
                _parse_policy(item, path)
            elif name == "trace_config":
                _parse_trace_config(item, path)
            elif name == "retry":
                _parse_retry_policy(item, path)
            elif name == "circuit_breaker":
                _parse_circuit_breaker(item, path, partial=True)
            elif name == "batch":
                _parse_batch_execution(item, PoolKind.BATCH)
    return _freeze_mapping(document)


def dump_pool_config(config: PoolConfig) -> dict[str, Any]:
    payload: dict[str, Any] = {
        key: value for key, value in config.raw.items() if key not in _POOL_CONFIG_TYPED_KEYS
    }
    payload["kind"] = config.kind.value
    for name in ("execution", "planning", "decision_defaults"):
        options = getattr(config, name)
        if config.kind is PoolKind.BATCH and name != "planning":
            continue
        payload[name] = {
            **options.extra,
            **{
                item.name: getattr(options, item.name)
                for item in fields(options)
                if item.name != "extra"
            },
        }
    if config.request_defaults.to_config_dict():
        payload["request_defaults"] = config.request_defaults.to_config_dict()
    raw_models = config.raw.get("models", ())
    models_by_name = (
        {item.get("name"): item for item in raw_models if isinstance(item, Mapping)}
        if isinstance(raw_models, Sequence)
        else {}
    )
    payload["models"] = [
        _dump_model_spec(model, models_by_name.get(model.name, {})) for model in config.models
    ]
    payload["policy"] = {
        "objective": config.policy.objective.value,
        "allow_splitting": config.policy.allow_splitting,
        "max_parallel_subrequests": config.policy.max_parallel_subrequests,
        "max_estimated_cost": _dump_optional_decimal(config.policy.max_estimated_cost),
        "split_strategy": config.policy.split_strategy.value,
        "cost_bound": config.policy.cost_bound.value,
    }
    tokenization_kind = config.tokenization.kind
    payload["tokenization"] = {
        **{
            name: item
            for name, item in _configuration_extensions(
                config.raw.get("tokenization"), TokenizationConfig
            ).items()
            if name in {"metadata", "extensions"}
        },
        "kind": tokenization_kind.value
        if isinstance(tokenization_kind, TokenizationKind)
        else tokenization_kind,
        "encoding": config.tokenization.encoding,
        "chars_per_token": config.tokenization.chars_per_token,
        "message_overhead_tokens": config.tokenization.message_overhead_tokens,
        "reply_overhead_tokens": config.tokenization.reply_overhead_tokens,
        **config.tokenization.options,
    }
    if config.trace_config is not None:
        payload["trace_config"] = {
            "root": str(config.trace_config.root),
            "capture_content": config.trace_config.capture_content,
        }
    if config.circuit_breaker is not None:
        breaker = config.circuit_breaker
        payload["circuit_breaker"] = {
            "transient_threshold": breaker.transient_threshold,
            "base_cooldown_seconds": breaker.base_cooldown_seconds,
            "backoff_factor": breaker.backoff_factor,
            "max_cooldown_seconds": breaker.max_cooldown_seconds,
            "max_trips_before_eject": breaker.max_trips_before_eject,
            "structural_failures_before_eject": breaker.structural_failures_before_eject,
            "rejects_before_eject": breaker.rejects_before_eject,
            "successes_to_close": breaker.successes_to_close,
            "jitter_ratio": breaker.jitter_ratio,
            "ejection_seconds": breaker.ejection_seconds,
        }
    if config.retry is not None:
        payload["retry"] = {
            "max_attempts": config.retry.max_attempts,
            "backoff_seconds": config.retry.backoff_seconds,
            "allow_failover": config.retry.allow_failover,
            "backoff_multiplier": config.retry.backoff_multiplier,
            "max_backoff_seconds": config.retry.max_backoff_seconds,
            "jitter_ratio": config.retry.jitter_ratio,
        }
    if config.batch is not None:
        payload["batch"] = {
            "polling_interval_seconds": config.batch.polling_interval_seconds,
            "completion_timeout_seconds": config.batch.completion_timeout_seconds,
            "max_transient_poll_failures": config.batch.max_transient_poll_failures,
            "max_structural_failures": config.batch.max_structural_failures,
        }
    for section, value_type in (
        ("policy", PoolPolicy),
        ("trace_config", JobTraceConfig),
        ("circuit_breaker", CircuitBreakerPolicy),
        ("retry", RetryPolicy),
        ("batch", BatchExecutionConfig),
    ):
        if section in payload:
            payload[section] = {
                **_configuration_extensions(config.raw.get(section), value_type),
                **payload[section],
            }
    return payload


def _configuration_extensions(raw: object, value_type: type[Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    known = {item.name for item in fields(value_type)}
    extensions: dict[str, Any] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ConfigurationError("configuration extension keys must be strings")
        if key not in known:
            extensions[key] = value
    return extensions


def _dump_model_spec(model: ModelSpec, raw: Mapping[str, Any]) -> dict[str, Any]:
    spec: dict[str, Any] = {
        **_configuration_extensions(raw, ModelSpec),
        "name": model.name,
        "provider": model.provider,
        "model": model.model,
        "limits": {
            **_configuration_extensions(raw.get("limits"), ModelLimits),
            "context_window": model.limits.context_window,
            "max_output_tokens": model.limits.max_output_tokens,
            "max_parallel_requests": model.limits.max_parallel_requests,
            "tokens_per_minute": model.limits.tokens_per_minute,
            "requests_per_minute": model.limits.requests_per_minute,
            "fit_margin": model.limits.fit_margin,
        },
        "pricing": {
            **_configuration_extensions(raw.get("pricing"), ModelPricing),
            "input_per_1m": str(model.pricing.input_per_1m),
            "output_per_1m": str(model.pricing.output_per_1m),
            "cached_input_per_1m": _dump_optional_decimal(model.pricing.cached_input_per_1m),
            "batch_input_per_1m": _dump_optional_decimal(model.pricing.batch_input_per_1m),
            "batch_output_per_1m": _dump_optional_decimal(model.pricing.batch_output_per_1m),
            "batch_cached_input_per_1m": _dump_optional_decimal(
                model.pricing.batch_cached_input_per_1m
            ),
            **{
                name: str(value)
                for name in ("cache_write_input_per_1m", "batch_cache_write_input_per_1m")
                if (value := getattr(model.pricing, name)) is not None
            },
        },
        "quality": model.quality,
    }
    if model.batch is not None:
        limits = model.batch.limits
        raw_batch = raw.get("batch")
        raw_limits = raw_batch.get("limits") if isinstance(raw_batch, Mapping) else None
        spec["batch"] = {
            **_configuration_extensions(raw_batch, BatchModelConfig),
            "limits": {
                **_configuration_extensions(raw_limits, BatchLimits),
                "max_enqueued_input_tokens": limits.max_enqueued_input_tokens,
                "max_requests_per_batch": limits.max_requests_per_batch,
                "max_input_bytes": limits.max_input_bytes,
                "max_active_batches": limits.max_active_batches,
            },
        }
    if model.quota_group is not None:
        spec["quota_group"] = model.quota_group
    if model.supports_reasoning is not None:
        spec["supports_reasoning"] = model.supports_reasoning
    if model.connection_profile is not None:
        spec["connection_profile"] = model.connection_profile
    if model.connection is not None:
        spec["connection"] = model.connection.to_config_dict()
    if model.provider_options:
        spec["provider_options"] = mutable_json(model.provider_options)
    return spec


def _dump_optional_decimal(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


def _parse_model_spec(value: object, path: str) -> ModelSpec:
    from .connections import ConnectionBinding

    data = _expect_mapping(value, path)
    try:
        return ModelSpec(
            name=cast(str, data.get("name")),
            provider=_parse_provider_name(data.get("provider"), f"{path}.provider"),
            model=cast(str, data.get("model")),
            limits=_parse_limits(data.get("limits"), f"{path}.limits"),
            pricing=_parse_pricing(data.get("pricing"), f"{path}.pricing"),
            quality=_parse_quality(data.get("quality", 1.0), f"{path}.quality"),
            batch=_parse_batch(data.get("batch"), f"{path}.batch"),
            quota_group=_parse_quota_group(data.get("quota_group"), f"{path}.quota_group"),
            supports_reasoning=_parse_optional_bool(
                data.get("supports_reasoning"),
                f"{path}.supports_reasoning",
                InvalidModelConfigError,
            ),
            provider_options=_parse_provider_options(
                data.get("provider_options"), f"{path}.provider_options"
            ),
            connection_profile=data.get("connection_profile"),
            connection=None
            if data.get("connection") is None
            else ConnectionBinding.from_mapping(data["connection"]),
        )
    except ConfigurationError as exc:
        raise type(exc)(f"{path}: {exc}") from exc


def _parse_provider_options(value: object, path: str) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise InvalidModelConfigError(f"{path} must be a mapping")
    return cast(Mapping[str, Any], value)


def _parse_quota_group(value: object, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise InvalidModelConfigError(f"{path} must be a non-empty string")
    return value.strip()


def _parse_limits(value: object, path: str) -> ModelLimits:
    data = _expect_mapping(value, path)
    try:
        return ModelLimits(
            context_window=_parse_int(
                data.get("context_window"),
                f"{path}.context_window",
                InvalidModelConfigError,
            ),
            max_output_tokens=_parse_int(
                data.get("max_output_tokens"),
                f"{path}.max_output_tokens",
                InvalidModelConfigError,
            ),
            max_parallel_requests=_parse_int(
                data.get("max_parallel_requests"),
                f"{path}.max_parallel_requests",
                InvalidModelConfigError,
            ),
            tokens_per_minute=_parse_optional_int(
                data.get("tokens_per_minute"),
                f"{path}.tokens_per_minute",
                InvalidModelConfigError,
            ),
            requests_per_minute=_parse_optional_int(
                data.get("requests_per_minute"),
                f"{path}.requests_per_minute",
                InvalidModelConfigError,
            ),
            fit_margin=_parse_fit_margin(data.get("fit_margin", 0.05), f"{path}.fit_margin"),
        )
    except ConfigurationError as exc:
        raise type(exc)(f"{path}: {exc}") from exc


def _parse_fit_margin(value: object, path: str) -> float:
    require_finite_number(value, path, error_cls=InvalidModelConfigError)
    return float(cast(int | float, value))


def _parse_pricing(value: object, path: str) -> ModelPricing:
    data = _expect_mapping(value, path)
    try:
        return ModelPricing(
            input_per_1m=_parse_decimal(
                data.get("input_per_1m"),
                f"{path}.input_per_1m",
                InvalidModelConfigError,
            ),
            output_per_1m=_parse_decimal(
                data.get("output_per_1m"),
                f"{path}.output_per_1m",
                InvalidModelConfigError,
            ),
            cached_input_per_1m=_parse_optional_decimal(
                data.get("cached_input_per_1m"),
                f"{path}.cached_input_per_1m",
                InvalidModelConfigError,
            ),
            batch_input_per_1m=_parse_optional_decimal(
                data.get("batch_input_per_1m"),
                f"{path}.batch_input_per_1m",
                InvalidModelConfigError,
            ),
            batch_output_per_1m=_parse_optional_decimal(
                data.get("batch_output_per_1m"),
                f"{path}.batch_output_per_1m",
                InvalidModelConfigError,
            ),
            batch_cached_input_per_1m=_parse_optional_decimal(
                data.get("batch_cached_input_per_1m"),
                f"{path}.batch_cached_input_per_1m",
                InvalidModelConfigError,
            ),
            cache_write_input_per_1m=_parse_optional_decimal(
                data.get("cache_write_input_per_1m"),
                f"{path}.cache_write_input_per_1m",
                InvalidModelConfigError,
            ),
            batch_cache_write_input_per_1m=_parse_optional_decimal(
                data.get("batch_cache_write_input_per_1m"),
                f"{path}.batch_cache_write_input_per_1m",
                InvalidModelConfigError,
            ),
        )
    except ConfigurationError as exc:
        raise type(exc)(f"{path}: {exc}") from exc


def _parse_batch(value: object, path: str) -> BatchModelConfig | None:
    if value is None:
        return None
    data = _expect_mapping(value, path)
    limits = _expect_mapping(data.get("limits", {}), f"{path}.limits")
    return BatchModelConfig(
        limits=BatchLimits(
            max_enqueued_input_tokens=_parse_optional_int(
                limits.get("max_enqueued_input_tokens"),
                f"{path}.limits.max_enqueued_input_tokens",
                InvalidModelConfigError,
            ),
            max_requests_per_batch=_parse_optional_int(
                limits.get("max_requests_per_batch"),
                f"{path}.limits.max_requests_per_batch",
                InvalidModelConfigError,
            ),
            max_input_bytes=_parse_optional_int(
                limits.get("max_input_bytes"),
                f"{path}.limits.max_input_bytes",
                InvalidModelConfigError,
            ),
            max_active_batches=_parse_optional_int(
                limits.get("max_active_batches"),
                f"{path}.limits.max_active_batches",
                InvalidModelConfigError,
            ),
        )
    )


def _parse_policy(value: object, path: str) -> PoolPolicy:
    data = _expect_mapping(value, path)
    try:
        return PoolPolicy(
            objective=_parse_objective(data.get("objective", "balanced"), f"{path}.objective"),
            allow_splitting=_parse_bool(
                data.get("allow_splitting", True),
                f"{path}.allow_splitting",
                InvalidPolicyError,
            ),
            max_parallel_subrequests=_parse_int(
                data.get("max_parallel_subrequests", 32),
                f"{path}.max_parallel_subrequests",
                InvalidPolicyError,
            ),
            max_estimated_cost=_parse_optional_decimal(
                data.get("max_estimated_cost"),
                f"{path}.max_estimated_cost",
                InvalidPolicyError,
            ),
            split_strategy=_parse_split_strategy(
                data.get("split_strategy", "fit_only"),
                f"{path}.split_strategy",
            ),
            cost_bound=_parse_cost_bound(
                data.get("cost_bound", "pessimistic"),
                f"{path}.cost_bound",
            ),
        )
    except ConfigurationError as exc:
        raise type(exc)(f"{path}: {exc}") from exc


def _parse_trace_config(value: object, path: str) -> JobTraceConfig:
    data = _expect_mapping(value, path)
    root = data.get("root", "lmp-jobs")
    if not isinstance(root, str) or not root:
        raise ConfigurationError(f"{path}.root must be a non-empty string")
    return JobTraceConfig(
        root=root,
        capture_content=_parse_bool(
            data.get("capture_content", False),
            f"{path}.capture_content",
            ConfigurationError,
        ),
    )


def _parse_circuit_breaker(
    value: object, path: str, *, partial: bool = False
) -> CircuitBreakerPolicy:
    data = _expect_mapping(value, path)
    if partial:
        if "base_cooldown_seconds" in data and "max_cooldown_seconds" not in data:
            data = {**data, "max_cooldown_seconds": data["base_cooldown_seconds"]}
        elif "max_cooldown_seconds" in data and "base_cooldown_seconds" not in data:
            data = {**data, "base_cooldown_seconds": data["max_cooldown_seconds"]}
    defaults = CircuitBreakerPolicy()

    def _int(name: str, default: int) -> int:
        raw = data.get(name)
        return default if raw is None else _parse_int(raw, f"{path}.{name}", ConfigurationError)

    def _float(name: str, default: float) -> float:
        raw = data.get(name)
        return default if raw is None else _parse_float(raw, f"{path}.{name}")

    try:
        return CircuitBreakerPolicy(
            transient_threshold=_int("transient_threshold", defaults.transient_threshold),
            base_cooldown_seconds=_float("base_cooldown_seconds", defaults.base_cooldown_seconds),
            backoff_factor=_float("backoff_factor", defaults.backoff_factor),
            max_cooldown_seconds=_float("max_cooldown_seconds", defaults.max_cooldown_seconds),
            max_trips_before_eject=_int("max_trips_before_eject", defaults.max_trips_before_eject),
            structural_failures_before_eject=_int(
                "structural_failures_before_eject", defaults.structural_failures_before_eject
            ),
            rejects_before_eject=_int("rejects_before_eject", defaults.rejects_before_eject),
            successes_to_close=_int("successes_to_close", defaults.successes_to_close),
            jitter_ratio=_float("jitter_ratio", defaults.jitter_ratio),
            ejection_seconds=(
                None if data.get("ejection_seconds") is None else _float("ejection_seconds", 0.0)
            ),
        )
    except ValueError as exc:
        raise ConfigurationError(f"{path}: {exc}") from exc


def _parse_retry_policy(value: object, path: str) -> RetryPolicy:
    data = _expect_mapping(value, path)
    defaults = RetryPolicy()

    def _int(name: str, default: int) -> int:
        raw = data.get(name)
        return default if raw is None else _parse_int(raw, f"{path}.{name}", ConfigurationError)

    def _float(name: str, default: float) -> float:
        raw = data.get(name)
        return default if raw is None else _parse_float(raw, f"{path}.{name}")

    max_backoff_seconds = (
        None if data.get("max_backoff_seconds") is None else _float("max_backoff_seconds", 0.0)
    )
    try:
        return RetryPolicy(
            max_attempts=_int("max_attempts", defaults.max_attempts),
            backoff_seconds=_float("backoff_seconds", defaults.backoff_seconds),
            allow_failover=_parse_bool(
                data.get("allow_failover", defaults.allow_failover),
                f"{path}.allow_failover",
                ConfigurationError,
            ),
            backoff_multiplier=_float("backoff_multiplier", defaults.backoff_multiplier),
            max_backoff_seconds=max_backoff_seconds,
            jitter_ratio=_float("jitter_ratio", defaults.jitter_ratio),
        )
    except ValueError as exc:
        raise ConfigurationError(f"{path}: {exc}") from exc


def _expect_mapping(value: object, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{path} must be a mapping")
    mapping = cast(Mapping[object, Any], value)
    for key in mapping:
        if not isinstance(key, str):
            raise ConfigurationError(f"{path} keys must be strings")
    return cast(Mapping[str, Any], mapping)


def _expect_sequence(value: object, path: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ConfigurationError(f"{path} must be a sequence")
    return cast(Sequence[object], value)


def _parse_int(
    value: object,
    path: str,
    error_type: type[ConfigurationError],
) -> int:
    if isinstance(value, bool):
        raise error_type(f"{path} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as exc:
            raise error_type(f"{path} must be an integer") from exc
    raise error_type(f"{path} must be an integer")


def _parse_optional_int(
    value: object,
    path: str,
    error_type: type[ConfigurationError],
) -> int | None:
    if value is None:
        return None
    return _parse_int(value, path, error_type)


def _parse_decimal(
    value: object,
    path: str,
    error_type: type[ConfigurationError],
) -> Decimal:
    if isinstance(value, bool):
        raise error_type(f"{path} must be a decimal number")
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, int | float | str):
        try:
            number = Decimal(str(value))
        except InvalidOperation as exc:
            raise error_type(f"{path} must be a decimal number") from exc
    else:
        raise error_type(f"{path} must be a decimal number")
    if not number.is_finite():
        raise error_type(f"{path} must be a finite decimal number")
    return number


def _parse_float(
    value: object,
    path: str,
    error_type: type[ConfigurationError] = ConfigurationError,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise error_type(f"{path} must be a number")
    number: int | float
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError as exc:
            raise error_type(f"{path} must be a number") from exc
    else:
        number = value
    require_finite_number(number, path, error_cls=error_type)
    return float(number)


def _parse_optional_decimal(
    value: object,
    path: str,
    error_type: type[ConfigurationError],
) -> Decimal | None:
    if value is None:
        return None
    return _parse_decimal(value, path, error_type)


def _parse_bool(
    value: object,
    path: str,
    error_type: type[ConfigurationError],
) -> bool:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    if not isinstance(value, bool):
        raise error_type(f"{path} must be a boolean")
    return value


def _parse_optional_bool(
    value: object,
    path: str,
    error_type: type[ConfigurationError],
) -> bool | None:
    if value is None:
        return None
    return _parse_bool(value, path, error_type)


def _parse_quality(value: object, path: str) -> float:
    return _parse_float(value, path, InvalidModelConfigError)


def _parse_provider_name(value: object, path: str) -> ProviderName:
    if not isinstance(value, str) or not value:
        raise InvalidModelConfigError(f"{path} must be a non-empty string")
    return normalize_provider_name(value)


def _parse_objective(value: object, path: str) -> PolicyObjective:
    return _parse_enum(PolicyObjective, value, path, InvalidPolicyError)


def _parse_split_strategy(value: object, path: str) -> SplitStrategy:
    return _parse_enum(SplitStrategy, value, path, InvalidPolicyError)


def _parse_cost_bound(value: object, path: str) -> CostBound:
    return _parse_enum(CostBound, value, path, InvalidPolicyError)


def _parse_enum(
    enum_type: type[StrEnum],
    value: object,
    path: str,
    error_cls: type[ConfigurationError] = ConfigurationError,
):
    if not isinstance(value, str) or not value:
        choices = ", ".join(item.value for item in enum_type)
        raise error_cls(f"{path} must be one of: {choices}")
    try:
        return enum_type(value)
    except ValueError as exc:
        choices = ", ".join(item.value for item in enum_type)
        raise error_cls(f"{path} must be one of: {choices}") from exc


def _parse_tokenization(value: object, path: str) -> TokenizationConfig:
    if value is None:
        return TokenizationConfig()
    data = _expect_mapping(value, path)
    kind_value = data.get("kind", "tiktoken")
    if not isinstance(kind_value, str) or not kind_value.strip():
        raise ConfigurationError(f"{path}.kind must be a non-empty string")
    normalized_kind = kind_value.strip()
    try:
        kind: str = TokenizationKind(normalized_kind)
    except ValueError:
        kind = normalized_kind
    encoding = data.get("encoding", "o200k_base")
    if not isinstance(encoding, str) or not encoding:
        raise ConfigurationError(f"{path}.encoding must be a non-empty string")
    chars = _parse_int(
        data.get("chars_per_token", 4), f"{path}.chars_per_token", ConfigurationError
    )
    return TokenizationConfig(
        kind=kind,
        encoding=encoding,
        chars_per_token=chars,
        message_overhead_tokens=data.get("message_overhead_tokens", 4),
        reply_overhead_tokens=data.get("reply_overhead_tokens", 3),
        options=_freeze_mapping(
            {
                key: item
                for key, item in data.items()
                if key
                not in {
                    "kind",
                    "encoding",
                    "chars_per_token",
                    "message_overhead_tokens",
                    "reply_overhead_tokens",
                    "metadata",
                    "extensions",
                }
            }
        ),
    )


def _parse_batch_execution(value: object, kind: PoolKind) -> BatchExecutionConfig | None:
    if value is None:
        return BatchExecutionConfig() if kind is PoolKind.BATCH else None
    if kind is not PoolKind.BATCH:
        raise ConfigurationError("batch settings require kind: batch")
    data = _expect_mapping(value, "batch")
    allowed = {
        "polling_interval_seconds",
        "completion_timeout_seconds",
        "max_transient_poll_failures",
        "max_structural_failures",
    }
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigurationError("batch contains unknown fields: " + ", ".join(unknown))
    defaults = BatchExecutionConfig()
    return BatchExecutionConfig(
        polling_interval_seconds=data.get(
            "polling_interval_seconds", defaults.polling_interval_seconds
        ),
        completion_timeout_seconds=data.get(
            "completion_timeout_seconds", defaults.completion_timeout_seconds
        ),
        max_transient_poll_failures=data.get(
            "max_transient_poll_failures", defaults.max_transient_poll_failures
        ),
        max_structural_failures=data.get(
            "max_structural_failures", defaults.max_structural_failures
        ),
    )


def _freeze_mapping(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({key: _freeze_value(value) for key, value in mapping.items()})


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        nested = cast(Mapping[object, Any], value)
        return MappingProxyType({str(key): _freeze_value(item) for key, item in nested.items()})
    if isinstance(value, list):
        return tuple(_freeze_value(item) for item in value)
    return value


def interpolate_value(
    value: object,
    path: str,
    *,
    env: Mapping[str, str] | None = None,
    max_string_bytes: int | None = None,
) -> object:
    environment = os.environ if env is None else env
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, Any], value)
        return {
            str(key): interpolate_value(
                item, f"{path}.{key}", env=environment, max_string_bytes=max_string_bytes
            )
            for key, item in mapping.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            interpolate_value(
                item, f"{path}[{index}]", env=environment, max_string_bytes=max_string_bytes
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, str):
        return _interpolate_string(value, path, environment, max_bytes=max_string_bytes)
    return value


def _interpolate_string(
    value: str, path: str, env: Mapping[str, str], *, max_bytes: int | None = None
) -> str:
    cache: dict[tuple[str, str | None], tuple[str, int]] = {}

    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        default = match.group("default")
        key = (name, default)
        if key in cache:
            return cache[key][0]
        resolved = env.get(name)
        if resolved is None:
            resolved = default
        if resolved is None:
            raise ConfigurationError(f"{path} references unset environment variable {name}")
        if not isinstance(resolved, str):
            raise ConfigurationError(f"{path}: environment variable {name} must contain text")
        byte_count = 0
        if max_bytes is not None:
            if len(resolved) > max_bytes:
                raise ConfigurationError(f"{path}: max_expanded_string_bytes limit exceeded")
            try:
                byte_count = len(resolved.encode("utf-8"))
            except UnicodeError as exc:
                raise ConfigurationError(f"{path}: invalid Unicode environment value") from exc
        cache[key] = (resolved, byte_count)
        return resolved

    if max_bytes is not None:
        size = len(value.encode("utf-8"))
        for match in _ENV_PATTERN.finditer(value):
            replace(match)
            size += cache[(match.group("name"), match.group("default"))][1]
            size -= len(match.group().encode("utf-8"))
        if size > max_bytes:
            raise ConfigurationError(f"{path}: max_expanded_string_bytes limit exceeded")

    return _ENV_PATTERN.sub(replace, value)
