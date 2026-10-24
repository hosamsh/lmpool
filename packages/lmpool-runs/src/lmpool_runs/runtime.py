
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_type_hints

from lmpool.documents import DocumentLimits, TabularInputLimits
from lmpool.errors import ConfigurationError
from lmpool.validation import expect_mapping, freeze_mapping, mutable_json, require_finite_number

from .limits import SourceLimits

RUNTIME_CONTRACT_VERSION = 1


def _duration(value: object, path: str, *, zero: bool = False) -> None:
    require_finite_number(
        value,
        path,
        error_cls=ConfigurationError,
        **({"minimum": 0} if zero else {"exclusive_minimum": 0}),
    )


@dataclass(frozen=True, slots=True)
class RuntimeStateConfig:
    path: Path | None = None
    index_path: Path | None = None

    def __post_init__(self) -> None:
        for name in ("path", "index_path"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Path):
                raise ConfigurationError(f"runtime.state.{name} must be a Path or None")


@dataclass(frozen=True, slots=True)
class SQLiteConfig:
    busy_timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        _duration(self.busy_timeout_seconds, "runtime.sqlite.busy_timeout_seconds", zero=True)


@dataclass(frozen=True, slots=True)
class WorkerLeaseConfig:
    heartbeat_interval_seconds: float = 30.0
    retry_interval_seconds: float = 1.0
    max_failures: int = 3
    stale_after_seconds: float = 120.0

    def __post_init__(self) -> None:
        for name in ("heartbeat_interval_seconds", "retry_interval_seconds", "stale_after_seconds"):
            _duration(getattr(self, name), f"runtime.worker.lease.{name}")
        if type(self.max_failures) is not int or self.max_failures < 1:
            raise ConfigurationError("runtime.worker.lease.max_failures must be a positive integer")


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    poll_interval_seconds: float = 1.0
    lease: WorkerLeaseConfig = WorkerLeaseConfig()

    def __post_init__(self) -> None:
        _duration(self.poll_interval_seconds, "runtime.worker.poll_interval_seconds")
        if not isinstance(self.lease, WorkerLeaseConfig):
            raise ConfigurationError("runtime.worker.lease must be a WorkerLeaseConfig")


@dataclass(frozen=True, slots=True)
class WatchConfig:
    poll_interval_seconds: float = 1.0

    def __post_init__(self) -> None:
        _duration(self.poll_interval_seconds, "runtime.watch.poll_interval_seconds")


@dataclass(frozen=True, slots=True)
class RuntimeInputConfig:
    documents: DocumentLimits = field(default_factory=DocumentLimits)
    sources: SourceLimits = field(default_factory=SourceLimits)
    tabular: TabularInputLimits = field(default_factory=TabularInputLimits)

    def __post_init__(self) -> None:
        if not isinstance(self.tabular, TabularInputLimits):
            raise ConfigurationError("runtime inputs.tabular requires TabularInputLimits")
        if not isinstance(self.documents, DocumentLimits) or not isinstance(
            self.sources, SourceLimits
        ):
            raise ConfigurationError("runtime inputs require typed DocumentLimits and SourceLimits")


@dataclass(frozen=True, slots=True)
class QuotaRuntimeConfig:
    initial_fill: float = 0.5

    def __post_init__(self) -> None:
        require_finite_number(
            self.initial_fill, "runtime.quota.initial_fill", error_cls=ConfigurationError, minimum=0
        )
        if self.initial_fill > 1:
            raise ConfigurationError("runtime.quota.initial_fill must be at most 1")


@dataclass(frozen=True, slots=True)
class ExportConfig:
    list_limit: int = 100
    event_query_limit: int = 500
    page_size: int = 1000
    events_limit: int = 2000

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if type(value) is not int or value < 1:
                raise ConfigurationError(f"runtime.export.{item.name} must be a positive integer")
        if (
            self.page_size > 1000
            or self.list_limit > 1000
            or self.events_limit > 5000
            or self.event_query_limit > 5000
        ):
            raise ConfigurationError(
                "runtime.export list/page and event limits exceed the 1000/5000 hard caps"
            )


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    state: RuntimeStateConfig = RuntimeStateConfig()
    sqlite: SQLiteConfig = SQLiteConfig()
    worker: WorkerConfig = WorkerConfig()
    watch: WatchConfig = WatchConfig()
    inputs: RuntimeInputConfig = RuntimeInputConfig()
    quota: QuotaRuntimeConfig = QuotaRuntimeConfig()
    export: ExportConfig = ExportConfig()
    extras: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name, cls in (
            ("state", RuntimeStateConfig),
            ("sqlite", SQLiteConfig),
            ("worker", WorkerConfig),
            ("watch", WatchConfig),
            ("inputs", RuntimeInputConfig),
            ("quota", QuotaRuntimeConfig),
            ("export", ExportConfig),
        ):
            if not isinstance(getattr(self, name), cls):
                raise ConfigurationError(f"runtime.{name} must be a {cls.__name__}")
        lease = self.worker.lease
        try:
            margin = (
                lease.heartbeat_interval_seconds
                + lease.max_failures * self.sqlite.busy_timeout_seconds
                + (lease.max_failures - 1) * lease.retry_interval_seconds
            )
        except OverflowError:
            margin = float("inf")
        if not lease.stale_after_seconds > margin:
            raise ConfigurationError(
                "runtime.worker.lease.stale_after_seconds must exceed heartbeat interval + "
                "max_failures * SQLite busy timeout + (max_failures - 1) * retry interval"
            )
        object.__setattr__(
            self,
            "extras",
            freeze_mapping(self.extras, "runtime.extras", error_cls=ConfigurationError),
        )

    @classmethod
    def from_mapping(cls, value: object) -> RuntimeConfig:
        extras: dict[str, Any] = {}
        parsed = _parse(cls, value, "runtime", extras)
        return cls(
            state=parsed.state,
            sqlite=parsed.sqlite,
            worker=parsed.worker,
            watch=parsed.watch,
            inputs=parsed.inputs,
            quota=parsed.quota,
            export=parsed.export,
            extras=extras,
        )

    def require_supported(self) -> None:
        if self.extras:
            raise ConfigurationError(
                f"{sorted(self.extras)[0]} has no implemented runtime consumer"
            )

    def to_config_dict(self) -> dict[str, Any]:
        data = _json(self)
        data.pop("extras")
        return data

    def lease_document(self) -> dict[str, Any]:
        return {
            "contract_version": RUNTIME_CONTRACT_VERSION,
            "lease": {
                name: int(value) if name == "max_failures" else float(value)
                for name, value in asdict(self.worker.lease).items()
            },
        }


def _json(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _json(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    return value


def _parse(cls: Any, value: object, path: str, extras: dict[str, Any]) -> Any:
    data = expect_mapping(value, path, error_cls=ConfigurationError)
    hints = get_type_hints(cls)
    known = {item.name for item in fields(cls)} - {"extras"}
    arguments: dict[str, Any] = {}
    for name, item in data.items():
        child = f"{path}.{name}"
        if name not in known:
            extras[child] = mutable_json(item)
        elif is_dataclass(hints[name]):
            arguments[name] = _parse(hints[name], item, child, extras)
        elif Path in get_args(hints[name]):
            if item is not None and (not isinstance(item, str) or not item.strip()):
                raise ConfigurationError(f"{child} must be a non-empty path or null")
            arguments[name] = None if item is None else Path(item)
        else:
            arguments[name] = item
    return cls(**arguments)


def runtime_schema(cls: Any = RuntimeConfig) -> dict[str, Any]:
    defaults = cls()
    properties: dict[str, Any] = {}
    for item in fields(cls):
        if item.name == "extras":
            continue
        value = getattr(defaults, item.name)
        if is_dataclass(value):
            schema = runtime_schema(type(value))
        elif cls is RuntimeStateConfig:
            schema = {"type": ["string", "null"], "minLength": 1}
        elif type(value) is int:
            schema = {"type": "integer", "minimum": 1}
            if cls is ExportConfig:
                schema["maximum"] = 1000 if item.name in {"page_size", "list_limit"} else 5000
        elif cls is QuotaRuntimeConfig:
            schema = {"type": "number", "minimum": 0, "maximum": 1}
        else:
            schema = {"type": "number", "minimum" if cls is SQLiteConfig else "exclusiveMinimum": 0}
        schema["default"] = _json(asdict(value) if is_dataclass(value) else value)
        properties[item.name] = schema
    return {"type": "object", "properties": properties, "additionalProperties": False}
