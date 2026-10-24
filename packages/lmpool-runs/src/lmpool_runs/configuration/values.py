
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .runtime import ResolvedRuntimeConfiguration

from lmpool.config import PoolConfig, dump_pool_config
from lmpool.documents import DEFAULT_DOCUMENT_LIMITS, DocumentLimits, validate_document
from lmpool.errors import ConfigurationError
from lmpool.request_options import RequestOptions
from lmpool.schema import pool_json_schema
from lmpool.serialization import canonical_hash
from lmpool.validation import expect_mapping, freeze_mapping, mutable_json, require_json_value

from .schema import selected_pool_schema

REDACTED = "<redacted>"


def mapping(value: object, path: str) -> Mapping[str, Any]:
    return expect_mapping(value, path, error_cls=ConfigurationError)


def frozen(value: Mapping[str, Any], path: str) -> Mapping[str, Any]:
    require_json_value(value, path, error_cls=ConfigurationError)
    return freeze_mapping(value, path, error_cls=ConfigurationError)


def absolute_base(value: Path) -> Path:
    if not value.is_absolute():
        raise ConfigurationError("configuration base_path must be absolute")
    return value


@dataclass(frozen=True, slots=True)
class ApplicationConfig:
    document: Mapping[str, Any] = field(repr=False)
    base_path: Path
    source: str = "workspace"
    document_limits: DocumentLimits = field(default=DEFAULT_DOCUMENT_LIMITS, repr=False)

    def __post_init__(self) -> None:
        validate_document(self.document, source=self.source, limits=self.document_limits)
        document = frozen(mapping(self.document, self.source), self.source)
        version = document.get("schema_version", 1)
        if type(version) is not int or version != 1:
            raise ConfigurationError("workspace schema_version must be integer 1")
        object.__setattr__(self, "document", document)
        object.__setattr__(self, "base_path", absolute_base(Path(self.base_path)))


@dataclass(frozen=True, slots=True)
class ConfigValue:
    value: Any = field(repr=False)
    source: str
    declared_path: str
    base_path: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", frozen({"value": self.value}, "origin")["value"])

    def inspection(self, path: str) -> dict[str, Any]:
        value = redact(self.value, path)
        if path.startswith("pool."):
            schema = selected_pool_schema()
            for part in path.split(".")[1:]:
                schema = schema.get("properties", {}).get(part, {})
            value = project(value, schema, path) if schema else REDACTED
        return {
            "value": value,
            "source": self.source,
            "declared_path": self.declared_path,
            "base_path": str(self.base_path),
        }


@dataclass(frozen=True, slots=True)
class ValueOrigin:
    winner: ConfigValue
    displaced: tuple[ConfigValue, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "displaced", tuple(self.displaced))

    def inspection(self, path: str) -> dict[str, Any]:
        return {
            "winner": self.winner.inspection(path),
            "displaced": [item.inspection(path) for item in self.displaced],
        }


@dataclass(frozen=True, slots=True)
class PreservedSection:
    path: str
    status: str
    value: Any = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", frozen({"value": self.value}, self.path)["value"])


@dataclass(frozen=True, slots=True)
class ResolvedConfiguration:
    pool: PoolConfig = field(repr=False)
    request: RequestOptions = field(repr=False)
    job_policies: Mapping[str, Any]
    origins: Mapping[str, ValueOrigin]
    preserved: tuple[PreservedSection, ...]
    identities: Mapping[str, Any]
    runtime: ResolvedRuntimeConfiguration

    def __post_init__(self) -> None:
        object.__setattr__(self, "job_policies", frozen(self.job_policies, "job policies"))
        object.__setattr__(self, "identities", frozen(self.identities, "identities"))
        object.__setattr__(self, "origins", MappingProxyType(dict(self.origins)))
        object.__setattr__(self, "preserved", tuple(self.preserved))

    def inspection(self) -> dict[str, Any]:
        effective = {
            "pool": project(dump_pool_config(self.pool), pool_json_schema(), "pool"),
            "request": redact(self.request.to_config_dict(), "request"),
            "job_policies": redact(mutable_json(self.job_policies), "job"),
            "runtime": self.runtime.config.to_config_dict(),
        }
        return {
            "stage": "inspection",
            "execution_ready": False,
            "validation_scope": "pool fields, job policies and declared request capabilities",
            "unchecked": ["workload sources", "compiler semantics", "provider options"],
            "effective": effective,
            "identities": mutable_json(self.identities),
            "inspection_fingerprint": canonical_hash(
                {"effective": effective, "identities": self.identities}
            ),
            "origins": {path: item.inspection(path) for path, item in sorted(self.origins.items())},
            "runtime_origins": self.runtime.inspection()["origins"],
            "preserved": [
                {"path": item.path, "status": item.status, "value": REDACTED}
                for item in self.preserved
            ],
        }


def redact(value: Any, path: str) -> Any:
    if any(part in {"metadata", "provider_options", "extensions"} for part in path.split(".")):
        return REDACTED
    if isinstance(value, Mapping):
        return {key: redact(item, f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [redact(item, path) for item in value]
    return value


def project(value: Any, schema: Mapping[str, Any], path: str) -> Any:
    if path.endswith(".provider_options"):
        return REDACTED
    if isinstance(value, Mapping):
        properties = schema.get("properties", {})
        return {
            key: project(item, properties[key], f"{path}.{key}")
            for key, item in value.items()
            if key in properties
        }
    if isinstance(value, (tuple, list)):
        return [project(item, schema.get("items", {}), path) for item in value]
    return value
