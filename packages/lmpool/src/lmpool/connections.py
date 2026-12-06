
from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

from .documents import DEFAULT_DOCUMENT_LIMITS, DocumentLimits, validate_document
from .errors import BackendError, ConfigurationError, FailureKind, ProviderCapabilityError
from .serialization import canonical_hash
from .validation import (
    expect_mapping,
    freeze_mapping,
    mutable_json,
    require_finite_number,
    require_non_empty_string,
)

if TYPE_CHECKING:
    from .model import ModelSpec
    from .providers import ProviderRegistry

CONNECTION_CONTRACT_VERSION = 1


@dataclass(frozen=True, slots=True)
class _ScopedSecretEnv:
    env: Mapping[str, str]
    strict: bool = False


_SCOPED_SECRET_ENV: ContextVar[_ScopedSecretEnv | None] = ContextVar(
    "lmpool_scoped_secret_env", default=None
)


@contextmanager
def scoped_secret_env(
    env: Mapping[str, str],
    *,
    strict: bool = False,
) -> Iterator[None]:
    """Bind async-task-isolated secret/connection environment variables without mutating os.environ.

    When strict=True, SecretRef.resolve() and effective_secret_env() will not fall back to
    process-global os.environ, preventing cross-tenant or host credential leakage.
    """
    frozen = {str(k): str(v) for k, v in env.items()}
    token = _SCOPED_SECRET_ENV.set(_ScopedSecretEnv(env=frozen, strict=bool(strict)))
    try:
        yield
    finally:
        _SCOPED_SECRET_ENV.reset(token)


def resolve_secret_env(name: str) -> str | None:
    """Resolve an environment variable from the active scoped_secret_env (or os.environ)."""
    scoped = _SCOPED_SECRET_ENV.get()
    if scoped is not None:
        if name in scoped.env:
            return scoped.env[name]
        if scoped.strict:
            return None
    return os.environ.get(name)


def effective_secret_env() -> dict[str, str]:
    """Return the effective environment mapping for connection resolution in the current task."""
    scoped = _SCOPED_SECRET_ENV.get()
    if scoped is None:
        return dict(os.environ)
    if scoped.strict:
        return dict(scoped.env)
    return {**os.environ, **scoped.env}


@dataclass(frozen=True, slots=True)
class SecretRef:
    env: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.env, str)
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.env) is None
        ):
            raise ConfigurationError("credential.env must be an environment variable name")

    @classmethod
    def from_mapping(cls, value: object) -> SecretRef:
        data = expect_mapping(value, "credential", error_cls=ConfigurationError)
        if set(data) != {"env"}:
            raise ConfigurationError(
                "credential must contain only an env reference; raw secrets are forbidden"
            )
        return cls(data["env"])

    def resolve(self) -> str:
        value = resolve_secret_env(self.env)
        if not value:
            raise BackendError(
                f"credential environment variable {self.env} is missing or empty",
                classification=FailureKind.STRUCTURAL,
            )
        return value


def normalize_endpoint(value: object) -> str:
    require_non_empty_string(value, "connection.endpoint", error_cls=ConfigurationError)
    assert isinstance(value, str)
    parts = urlsplit(value)
    try:
        port = parts.port
    except ValueError:
        raise ConfigurationError("connection.endpoint has an invalid port") from None
    if (
        value != value.strip()
        or parts.scheme not in {"https", "http"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise ConfigurationError(
            "connection.endpoint requires an absolute http(s) URL "
            "without credentials, query or fragment"
        )
    host = parts.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    if port is not None and (parts.scheme, port) not in {("https", 443), ("http", 80)}:
        host += f":{port}"
    return urlunsplit((parts.scheme, host, parts.path.rstrip("/"), "", ""))


@dataclass(frozen=True, slots=True)
class ConnectionBinding:
    provider: str
    adapter_version: int
    settings_identity: str
    settings_version: int
    endpoint: str | None
    account: str
    credential: SecretRef
    api_version: str | None = None
    quota_endpoint: str | None = None
    timeout_seconds: float = 600.0
    options: Mapping[str, Any] = field(default_factory=dict, hash=False)
    contract_version: int = CONNECTION_CONTRACT_VERSION

    def __post_init__(self) -> None:
        for name in ("provider", "settings_identity", "account"):
            value = getattr(self, name)
            require_non_empty_string(value, f"connection.{name}", error_cls=ConfigurationError)
            if value != value.strip():
                raise ConfigurationError(f"connection.{name} must not have outer whitespace")
        for name in ("adapter_version", "settings_version", "contract_version"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ConfigurationError(f"connection.{name} must be a positive integer")
        if self.contract_version != CONNECTION_CONTRACT_VERSION:
            raise ConfigurationError("captured connection contract is unavailable")
        if not isinstance(self.credential, SecretRef):
            raise ConfigurationError("connection.credential must be a SecretRef")
        if self.endpoint is not None:
            object.__setattr__(self, "endpoint", normalize_endpoint(self.endpoint))
        if self.api_version is not None:
            require_non_empty_string(
                self.api_version, "connection.api_version", error_cls=ConfigurationError
            )
        object.__setattr__(
            self,
            "quota_endpoint",
            self.endpoint
            if self.quota_endpoint is None
            else normalize_endpoint(self.quota_endpoint),
        )
        require_finite_number(
            self.timeout_seconds,
            "connection.timeout_seconds",
            exclusive_minimum=0,
            error_cls=ConfigurationError,
        )
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))
        object.__setattr__(
            self,
            "options",
            freeze_mapping(self.options, "connection.options", error_cls=ConfigurationError),
        )

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "provider": self.provider,
            "adapter_version": self.adapter_version,
            "settings_identity": self.settings_identity,
            "settings_version": self.settings_version,
            "endpoint": self.endpoint,
            "account": self.account,
            "credential": {"env": self.credential.env},
            "api_version": self.api_version,
            "quota_endpoint": self.quota_endpoint,
            "timeout_seconds": self.timeout_seconds,
            "options": mutable_json(self.options),
        }

    @classmethod
    def from_mapping(cls, value: object) -> ConnectionBinding:
        data = dict(expect_mapping(value, "connection", error_cls=ConfigurationError))
        fields = set(cls.__dataclass_fields__)
        if set(data) != fields:
            raise ConfigurationError(
                "captured connection requires exactly the versioned binding fields"
            )
        data["credential"] = SecretRef.from_mapping(data["credential"])
        return cls(**data)

    @property
    def backend_identity(self) -> str:
        return canonical_hash(self.to_config_dict())

    @property
    def quota_identity(self) -> str:
        return canonical_hash(
            {
                "provider": self.provider,
                "endpoint": self.quota_endpoint,
                "account": self.account,
                "scopes": self.options,
            }
        )


@dataclass(frozen=True, slots=True)
class ConnectionDescriptor:
    identity: str
    defaults: Callable[[Mapping[str, str]], Mapping[str, Any]]
    backend_factory: Callable[[ConnectionBinding], Any]
    option_names: tuple[str, ...] = ()
    api_version_supported: bool = False
    api_version_required: bool = False
    endpoint_account: bool = False
    endpoint_scope: Callable[[str], str] | None = None
    default_timeout_seconds: float = 600.0
    contract_version: int = 1

    def __post_init__(self) -> None:
        require_finite_number(
            self.default_timeout_seconds,
            "connection default timeout",
            exclusive_minimum=0,
            error_cls=ConfigurationError,
        )
        require_non_empty_string(
            self.identity, "connection settings identity", error_cls=ConfigurationError
        )
        if type(self.contract_version) is not int or self.contract_version < 1:
            raise ConfigurationError("connection settings version must be a positive integer")
        if not callable(self.defaults) or not callable(self.backend_factory):
            raise ConfigurationError("connection defaults/backend factory must be callable")
        if (
            not isinstance(self.option_names, tuple)
            or any(not isinstance(name, str) for name in self.option_names)
            or len(set(self.option_names)) != len(self.option_names)
        ):
            raise ConfigurationError("connection option_names must be a tuple of unique strings")
        for name in self.option_names:
            require_non_empty_string(name, "connection option name", error_cls=ConfigurationError)
        for name in ("api_version_supported", "api_version_required", "endpoint_account"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigurationError(f"connection descriptor {name} must be a boolean")
        if self.api_version_required and not self.api_version_supported:
            raise ConfigurationError("required API versions must be supported by their owner")

    def resolve(
        self,
        provider: str,
        adapter_version: int,
        value: Mapping[str, Any],
        *,
        env: Mapping[str, str],
        explicit: bool,
        literal_paths: frozenset[str] = frozenset(),
        limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
    ) -> ConnectionBinding:
        from .config import interpolate_value

        value = expect_mapping(value, "connection profile", error_cls=ConfigurationError)
        validate_document(value, source="connection profile", limits=limits)

        allowed = {
            "provider",
            "endpoint",
            "account",
            "credential",
            "api_version",
            "timeout_seconds",
            "options",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ConfigurationError(
                f"provider connection field {sorted(unknown)[0]!r} is not supported"
            )
        if value.get("provider", None if explicit else provider) != provider:
            raise ConfigurationError("connection profile provider does not match model provider")
        if explicit and not self.endpoint_account and "account" not in value:
            raise ConfigurationError(
                "connection profiles require an explicit non-secret account identity"
            )
        data = {**self.defaults(env), **value}
        validate_document(data, source="connection", limits=limits)
        for name in ("endpoint", "account", "api_version"):
            if name in value and name not in literal_paths:
                data[name] = interpolate_value(
                    data[name],
                    f"connection.{name}",
                    env=env,
                    max_string_bytes=limits.max_expanded_string_bytes,
                )
        if data.get("endpoint") is not None:
            data["endpoint"] = normalize_endpoint(data["endpoint"])
        if not data.get("endpoint"):
            raise ConfigurationError(
                "provider connection requires a resolved endpoint before construction or acceptance"
            )
        quota_endpoint = data.get("endpoint")
        if quota_endpoint is not None and self.endpoint_scope is not None:
            quota_endpoint = self.endpoint_scope(quota_endpoint)
        if self.endpoint_account and "account" not in value:
            data["account"] = quota_endpoint or "unconfigured"
        if data.get("api_version") is not None and not self.api_version_supported:
            raise ConfigurationError("connection.api_version is not supported by this provider")
        if data.get("api_version") is None and self.api_version_required:
            raise ConfigurationError("connection.api_version must be resolved before acceptance")
        options = dict(
            expect_mapping(
                data.get("options", {}), "connection.options", error_cls=ConfigurationError
            )
        )
        if set(options) - set(self.option_names):
            raise ConfigurationError("connection.options contains unsupported fields")
        for name in self.option_names:
            options.setdefault(name, "")
        for name, item in options.items():
            options[name] = (
                interpolate_value(
                    item,
                    f"connection.options.{name}",
                    env=env,
                    max_string_bytes=limits.max_expanded_string_bytes,
                )
                if name in value.get("options", {}) and f"options.{name}" not in literal_paths
                else item
            )
            if not isinstance(options[name], str):
                raise ConfigurationError(f"connection.options.{name} must be a string")
        timeout = data.get("timeout_seconds", self.default_timeout_seconds)
        if isinstance(timeout, str) and "${" in timeout:
            from .documents import parse_json

            timeout = parse_json(
                str(
                    interpolate_value(
                        timeout,
                        "connection.timeout_seconds",
                        env=env,
                        max_string_bytes=limits.max_expanded_string_bytes,
                    )
                ),
                source="connection.timeout_seconds",
            )
        return ConnectionBinding(
            provider=provider,
            adapter_version=adapter_version,
            settings_identity=self.identity,
            settings_version=self.contract_version,
            endpoint=data.get("endpoint"),
            quota_endpoint=quota_endpoint,
            account=data.get("account", "default"),
            credential=SecretRef.from_mapping(data["credential"]),
            api_version=data.get("api_version"),
            timeout_seconds=timeout,
            options=options,
        )

    def validate(self, binding: ConnectionBinding, adapter_version: int) -> None:
        if binding.endpoint is None:
            raise ProviderCapabilityError("captured provider connection lacks its endpoint")
        expected_scope = binding.endpoint
        if binding.endpoint is not None and self.endpoint_scope is not None:
            expected_scope = self.endpoint_scope(binding.endpoint)
        if binding.quota_endpoint != expected_scope:
            raise ProviderCapabilityError(
                "captured provider quota endpoint does not match its settings owner"
            )
        if any(not isinstance(item, str) for item in binding.options.values()):
            raise ProviderCapabilityError("captured provider connection options must be strings")
        if (
            binding.adapter_version != adapter_version
            or binding.settings_identity != self.identity
            or binding.settings_version != self.contract_version
        ):
            raise ProviderCapabilityError("captured provider connection identity is unavailable")
        if set(binding.options) - set(self.option_names):
            raise ProviderCapabilityError("captured provider connection has unsupported options")
        if binding.api_version is not None and not self.api_version_supported:
            raise ProviderCapabilityError(
                "captured provider connection has unsupported API version"
            )
        if binding.api_version is None and self.api_version_required:
            raise ProviderCapabilityError("captured provider connection lacks its API version")


def resolve_model_connections(
    models: Sequence[ModelSpec],
    *,
    registry: ProviderRegistry,
    env: Mapping[str, str],
    profiles: Mapping[str, Any] | None = None,
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
    injected: frozenset[str] = frozenset(),
) -> tuple[ModelSpec, ...]:
    resolved = []
    profiles = {} if profiles is None else profiles
    for model in models:
        if (
            model.connection is None
            and model.connection_profile is None
            and (model.name in injected or model.provider in injected)
        ):
            resolved.append(model)
            continue
        adapter = registry.adapter(model.provider)
        descriptor = None if adapter is None else adapter.connection
        if model.connection is not None:
            if descriptor is None or adapter is None:
                raise ProviderCapabilityError(
                    f"provider {model.provider!r} cannot restore captured connections"
                )
            descriptor.validate(model.connection, adapter.contract_version)
            resolved.append(model)
            continue
        profile = model.connection_profile
        if profile is not None and (descriptor is None or adapter is None):
            raise ProviderCapabilityError(
                f"provider {model.provider!r} has no connection settings owner"
            )
        if profile is not None and profile not in profiles:
            raise ConfigurationError(f"providers.{profile} is not defined")
        if descriptor is None or adapter is None:
            resolved.append(model)
            continue
        binding = (
            descriptor.resolve(
                model.provider, adapter.contract_version, {}, env=env, explicit=False, limits=limits
            )
            if profile is None
            else resolve_connection_profile(
                profiles[profile], registry=registry, env=env, profile_name=profile, limits=limits
            )
        )
        if binding.provider != model.provider:
            raise ConfigurationError("connection profile provider does not match model provider")
        resolved.append(replace(model, connection=binding))
    return tuple(resolved)


def _profile_overrides(
    value: Mapping[str, Any], *, name: str, env: Mapping[str, str], descriptor: ConnectionDescriptor
) -> tuple[dict[str, Any], frozenset[str]]:
    from .documents import parse_json

    result = dict(expect_mapping(mutable_json(value), "profile", error_cls=ConfigurationError))
    paths = set()
    prefix = f"LMPOOL__PROVIDERS__{name.upper()}__"
    for variable in sorted(env):
        if not variable.startswith(prefix):
            continue
        parts = variable[len(prefix) :].lower().split("__")
        schema = connection_profile_schema(descriptor.option_names)
        for part in parts:
            if part not in schema.get("properties", {}):
                raise ConfigurationError(
                    f"{variable} does not address a registered connection setting"
                )
            schema = schema["properties"][part]
        kinds = schema.get("type", ())
        if kinds == "object":
            raise ConfigurationError(f"{variable} must address a scalar setting")
        raw = env[variable]
        item = (
            parse_json(raw, source=variable)
            if kinds == "number" or (raw == "null" and "null" in kinds)
            else raw
        )
        target = result
        for part in parts[:-1]:
            child = target.get(part, {})
            target[part] = dict(expect_mapping(child, variable, error_cls=ConfigurationError))
            target = target[part]
        target[parts[-1]] = item
        paths.add(".".join(parts))
    return result, frozenset(paths)


def resolve_connection_profile(
    value: object,
    *,
    registry: ProviderRegistry,
    env: Mapping[str, str],
    profile_name: str,
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
) -> ConnectionBinding:
    data = expect_mapping(value, f"providers.{profile_name}", error_cls=ConfigurationError)
    validate_document(data, source=f"providers.{profile_name}", limits=limits)
    provider = data.get("provider")
    if not isinstance(provider, str):
        raise ConfigurationError(
            f"providers.{profile_name}.provider must name a registered provider"
        )
    adapter = registry.require(provider)
    if adapter.connection is None:
        raise ProviderCapabilityError(f"provider {provider!r} has no connection settings owner")
    settings, literal = _profile_overrides(
        data, name=profile_name, env=env, descriptor=adapter.connection
    )
    return adapter.connection.resolve(
        provider,
        adapter.contract_version,
        settings,
        env=env,
        explicit=True,
        literal_paths=literal,
        limits=limits,
    )


def validate_profile_environment(
    profiles: Mapping[str, Any], *, env: Mapping[str, str], registry: ProviderRegistry
) -> None:
    for variable in env:
        if not variable.startswith("LMPOOL__PROVIDERS__"):
            continue
        parts = variable.split("__")
        if len(parts) < 4 or parts[2].lower() not in profiles:
            raise ConfigurationError(f"{variable} must address a declared provider profile scalar")
        name = parts[2].lower()
        data = expect_mapping(profiles[name], f"providers.{name}", error_cls=ConfigurationError)
        provider = data.get("provider")
        if not isinstance(provider, str):
            raise ConfigurationError(f"providers.{name}.provider must name a registered provider")
        adapter = registry.require(provider)
        if adapter.connection is None:
            raise ConfigurationError(f"{variable} provider has no connection settings owner")
        _profile_overrides(data, name=name, env=env, descriptor=adapter.connection)


def connection_profile_schema(option_names: Sequence[str] = ()) -> dict[str, Any]:
    return {
        "type": "object",
        "required": ["provider"],
        "properties": {
            "provider": {"type": "string", "minLength": 1},
            "endpoint": {"type": ["string", "null"]},
            "account": {"type": "string", "minLength": 1},
            "credential": {
                "type": "object",
                "required": ["env"],
                "properties": {"env": {"type": "string", "pattern": "^[A-Za-z_][A-Za-z0-9_]*$"}},
                "additionalProperties": False,
            },
            "api_version": {"type": ["string", "null"]},
            "timeout_seconds": {"type": "number", "exclusiveMinimum": 0, "default": 600},
            "options": {
                "type": "object",
                "properties": {name: {"type": "string"} for name in option_names},
                "additionalProperties": False,
            },
        },
        "additionalProperties": False,
    }


def connection_binding_schema() -> dict[str, Any]:
    properties = connection_profile_schema()["properties"]
    properties["options"] = {"type": "object"}
    properties["quota_endpoint"] = {"type": ["string", "null"]}
    properties.update(
        {
            "contract_version": {"const": CONNECTION_CONTRACT_VERSION},
            "adapter_version": {"type": "integer", "minimum": 1},
            "settings_identity": {"type": "string", "minLength": 1},
            "settings_version": {"type": "integer", "minimum": 1},
        }
    )
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
