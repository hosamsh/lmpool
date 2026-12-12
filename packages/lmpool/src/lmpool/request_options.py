from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Self, cast

from .documents import DEFAULT_DOCUMENT_LIMITS, DocumentLimits, parse_json, validate_document
from .errors import ConfigurationError
from .validation import (
    expect_mapping,
    freeze_mapping,
    mutable_json,
    require_finite_number,
    require_json_value,
)

if TYPE_CHECKING:
    from .request import CompletionRequest, OutputTokenExpansion, RequestPreferences


class Unset(Enum):
    VALUE = "unset"


UNSET = Unset.VALUE
REQUEST_OPTIONS_VERSION = 3

REASONING_EFFORT_LEVELS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

_SCALAR_REQUEST_FIELDS = ("max_output_tokens", "temperature", "reasoning_effort")
_NESTED_REQUEST_SECTIONS = ("preferences", "output_token_expansion")
_ALL_TOP_LEVEL_REQUEST_FIELDS = (*_SCALAR_REQUEST_FIELDS, *_NESTED_REQUEST_SECTIONS)


def clamp_reasoning_effort(
    canonical: str,
    *,
    scale: Sequence[str],
    target: str,
    supported: Sequence[str] | None = None,
) -> str:
    """Resolve a canonical reasoning effort onto a provider scale, clamping to supported levels."""
    if not supported:
        return target
    target_index = scale.index(target)
    prefer_lower = canonical in {"none", "minimal", "low"}
    return min(
        supported,
        key=lambda candidate: (
            abs(scale.index(candidate) - target_index),
            scale.index(candidate) if prefer_lower else -scale.index(candidate),
        ),
    )


@dataclass(frozen=True, slots=True)
class RequestSetting:
    path: str
    kind: Literal["integer", "number", "boolean", "string", "strings", "object"]
    default: Any
    description: str
    nullable: bool = False
    null_meaning: str | None = None
    unit: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: float | None = None
    choices: tuple[str, ...] | None = None
    merge: Literal["replace", "fields"] = "replace"
    capture: Literal["semantic", "execution-policy", "metadata"] = "semantic"
    owner: str = field(default="lmpool", init=False)
    secret: bool = field(default=False, init=False)
    contract_version: int = field(default=REQUEST_OPTIONS_VERSION, init=False)
    scopes: tuple[str, ...] = field(
        default=("request", "pool.request_defaults", "job.request"), init=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.default, Mapping):
            object.__setattr__(self, "default", _json_mapping(self.default, self.path))
        elif isinstance(self.default, Sequence) and not isinstance(self.default, str):
            object.__setattr__(self, "default", tuple(self.default))
        if self.choices is not None:
            object.__setattr__(self, "choices", tuple(self.choices))

    def validate(
        self,
        value: object,
        *,
        path: str | None = None,
        error_cls: type[Exception] = ConfigurationError,
    ) -> None:
        name = self.path if path is None else path
        if value is None and self.nullable:
            return
        if self.kind == "integer":
            if not isinstance(value, int) or isinstance(value, bool):
                raise error_cls(f"{name} must be an integer")
        elif self.kind == "number":
            require_finite_number(value, name, error_cls=error_cls)
        elif self.kind == "boolean":
            if not isinstance(value, bool):
                raise error_cls(f"{name} must be a boolean")
        elif self.kind == "string":
            if not isinstance(value, str) or not value:
                if self.choices is not None:
                    raise error_cls(f"{name} must be one of: {', '.join(self.choices)}")
                raise error_cls(f"{name} must be a non-empty string")
            if self.choices is not None and value not in self.choices:
                raise error_cls(f"{name} must be one of: {', '.join(self.choices)}")
        elif self.kind == "strings":
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
                raise error_cls(f"{name} must be a sequence of unique non-empty model names")
            seen: set[str] = set()
            for item in value:
                if not isinstance(item, str) or not item or item != item.strip():
                    raise error_cls(
                        f"{name} items must be non-empty names without outer whitespace"
                    )
                if item in seen:
                    raise error_cls(f"{name} must contain unique model names")
                seen.add(item)
        else:
            if not isinstance(value, Mapping):
                raise error_cls(f"{name} must be a mapping")
            require_json_value(value, name, error_cls=error_cls)
        if self.kind in {"integer", "number"}:
            numeric = cast(int | float, value)
            if self.minimum is not None and numeric < self.minimum:
                raise error_cls(f"{name} must be at least {self.minimum:g}")
            if self.maximum is not None and numeric > self.maximum:
                raise error_cls(f"{name} must be at most {self.maximum:g}")
            if self.exclusive_minimum is not None and numeric <= self.exclusive_minimum:
                raise error_cls(f"{name} must be greater than {self.exclusive_minimum:g}")

    def json_schema(self) -> Mapping[str, Any]:
        kind = "array" if self.kind == "strings" else self.kind
        schema: dict[str, Any] = {
            "type": [kind, "null"] if self.nullable else kind,
            "description": self.description,
            "default": mutable_json(self.default),
        }
        if self.minimum is not None:
            schema["minimum"] = self.minimum
        if self.maximum is not None:
            schema["maximum"] = self.maximum
        if self.exclusive_minimum is not None:
            schema["exclusiveMinimum"] = self.exclusive_minimum
        if self.choices is not None:
            schema["enum"] = [*self.choices, None] if self.nullable else list(self.choices)
        if self.kind == "strings":
            schema["items"] = {
                "type": "string",
                "minLength": 1,
                "pattern": r"^\S(?:[\s\S]*\S)?(?![\s\S])",
            }
            schema["uniqueItems"] = True
        return freeze_mapping(schema, self.path, error_cls=ConfigurationError)


def _json_mapping(value: Mapping[str, Any], path: str) -> Mapping[str, Any]:
    require_json_value(value, path, error_cls=ConfigurationError)
    return freeze_mapping(value, path, error_cls=ConfigurationError)


_SETTINGS = (
    RequestSetting(
        "max_output_tokens",
        "integer",
        None,
        "Required output cap; omission/null retains the owning kind's derived reservation.",
        nullable=True,
        null_meaning="derive the owning kind's output reservation",
        unit="tokens",
        minimum=1,
    ),
    RequestSetting(
        "temperature",
        "number",
        None,
        "Sampling temperature, subject to provider support.",
        nullable=True,
        null_meaning="delegate temperature to the provider",
        minimum=0,
        maximum=2,
    ),
    RequestSetting(
        "reasoning_effort",
        "string",
        None,
        "Canonical provider-agnostic reasoning effort level, mapped and clamped per model.",
        nullable=True,
        null_meaning="delegate reasoning effort to the provider or model provider_options",
        choices=REASONING_EFFORT_LEVELS,
        capture="semantic",
    ),
    RequestSetting(
        "preferences",
        "object",
        MappingProxyType({}),
        "Per-field routing and call preferences.",
        merge="fields",
    ),
    RequestSetting(
        "preferences.preferred_model_names",
        "strings",
        (),
        "Ordered preferred pool model names.",
    ),
    RequestSetting(
        "preferences.timeout_seconds",
        "number",
        None,
        "Per-attempt request deadline.",
        nullable=True,
        null_meaning="no request deadline",
        unit="seconds",
        exclusive_minimum=0,
        capture="execution-policy",
    ),
    RequestSetting(
        "preferences.stream_transport",
        "boolean",
        False,
        "Request streamed provider transport.",
        capture="execution-policy",
    ),
    RequestSetting(
        "preferences.first_chunk_timeout_seconds",
        "number",
        None,
        "Deadline for the first streamed response chunk.",
        nullable=True,
        null_meaning="no first-chunk deadline",
        unit="seconds",
        exclusive_minimum=0,
        capture="execution-policy",
    ),
    RequestSetting(
        "preferences.metadata",
        "object",
        MappingProxyType({}),
        "Inert request-preference metadata.",
        capture="metadata",
    ),
    RequestSetting(
        "output_token_expansion",
        "object",
        MappingProxyType({}),
        "Bounded online output-token expansion policy on length truncation.",
        merge="fields",
        capture="execution-policy",
    ),
    RequestSetting(
        "output_token_expansion.enabled",
        "boolean",
        False,
        "Enable bounded online retries with expanded max_output_tokens on length truncation.",
        capture="execution-policy",
    ),
    RequestSetting(
        "output_token_expansion.multiplier",
        "number",
        2.0,
        "Growth factor applied to max_output_tokens on each length-truncation expansion.",
        minimum=1.5,
        maximum=8.0,
        capture="execution-policy",
    ),
    RequestSetting(
        "output_token_expansion.max_tokens",
        "integer",
        None,
        "Optional expansion output-token ceiling; also bounded by the model output limit.",
        nullable=True,
        null_meaning="bound expansion only by model.limits.max_output_tokens",
        unit="tokens",
        minimum=1,
        capture="execution-policy",
    ),
    RequestSetting(
        "output_token_expansion.max_expansions",
        "integer",
        2,
        "Maximum number of length-truncation output-token expansions per candidate.",
        minimum=1,
        maximum=5,
        capture="execution-policy",
    ),
)


def request_settings() -> tuple[RequestSetting, ...]:
    return _SETTINGS


def request_setting(path: str) -> RequestSetting:
    for setting in _SETTINGS:
        if setting.path == path:
            return setting
    raise ConfigurationError(f"unknown core request setting {path!r}")


def _selected_paths(supported_fields: Collection[str] | None) -> frozenset[str]:
    all_paths = frozenset(setting.path for setting in _SETTINGS)
    if supported_fields is None:
        return all_paths
    if isinstance(supported_fields, (str, bytes)):
        raise ConfigurationError("supported_fields must be a collection of request setting paths")
    selected: set[str] = set()
    for path in supported_fields:
        if path not in all_paths:
            raise ConfigurationError(f"unknown core request setting {path!r}")
        selected.add(path)
        for section in _NESTED_REQUEST_SECTIONS:
            prefix = f"{section}."
            if path == section:
                selected.update(name for name in all_paths if name.startswith(prefix))
            elif path.startswith(prefix):
                selected.add(section)
    return frozenset(selected)


def request_options_schema(*, supported_fields: Collection[str] | None = None) -> Mapping[str, Any]:
    selected = _selected_paths(supported_fields)
    nested_prefixes = tuple(f"{section}." for section in _NESTED_REQUEST_SECTIONS)
    properties: dict[str, Any] = {}
    for setting in _SETTINGS:
        if setting.path not in selected or setting.path.startswith(nested_prefixes):
            continue
        schema = dict(setting.json_schema())
        if setting.path in _NESTED_REQUEST_SECTIONS:
            prefix = f"{setting.path}."
            schema["properties"] = {
                child.path.removeprefix(prefix): child.json_schema()
                for child in _SETTINGS
                if child.path.startswith(prefix) and child.path in selected
            }
            schema["additionalProperties"] = False
        properties[setting.path] = schema
    return freeze_mapping(
        {"type": "object", "properties": properties, "additionalProperties": False},
        "request schema",
        error_cls=ConfigurationError,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestPreferenceOptions:
    preferred_model_names: Sequence[str] | Unset = UNSET
    timeout_seconds: float | None | Unset = UNSET
    stream_transport: bool | Unset = UNSET
    first_chunk_timeout_seconds: float | None | Unset = UNSET
    metadata: Mapping[str, Any] | Unset = UNSET
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for setting in _SETTINGS:
            if not setting.path.startswith("preferences."):
                continue
            name = setting.path.removeprefix("preferences.")
            value = getattr(self, name)
            if value is not UNSET:
                setting.validate(value)
        if not isinstance(self.preferred_model_names, Unset):
            object.__setattr__(self, "preferred_model_names", tuple(self.preferred_model_names))
        if not isinstance(self.metadata, Unset):
            object.__setattr__(
                self, "metadata", _json_mapping(self.metadata, "preferences.metadata")
            )
        _freeze_extras(self, _preference_names())

    @property
    def supplied_fields(self) -> frozenset[str]:
        return frozenset(name for name in _preference_names() if getattr(self, name) is not UNSET)

    @classmethod
    def from_mapping(cls, value: object, *, path: str = "preferences") -> Self:
        data = expect_mapping(value, path, error_cls=ConfigurationError)
        known = {name: data[name] for name in _preference_names() if name in data}
        for name, item in known.items():
            request_setting(f"preferences.{name}").validate(item, path=f"{path}.{name}")
        return cls(**known, extra={name: item for name, item in data.items() if name not in known})

    def to_config_dict(self) -> dict[str, Any]:
        return {
            **{
                name: mutable_json(getattr(self, name))
                for name in _preference_names()
                if name in self.supplied_fields
            },
            **cast(dict[str, Any], mutable_json(self.extra)),
        }

    def overlay(self, *higher_priority: RequestPreferenceOptions) -> Self:
        result = self
        for higher in higher_priority:
            if not isinstance(higher, RequestPreferenceOptions):
                raise ConfigurationError("preference layers must be RequestPreferenceOptions")
            result = replace(
                result,
                **{name: getattr(higher, name) for name in higher.supplied_fields},
                extra={**result.extra, **higher.extra},
            )
        return result

    def apply(self, preferences: RequestPreferences) -> RequestPreferences:
        from .request import RequestPreferences

        if not isinstance(preferences, RequestPreferences):
            raise ConfigurationError("preferences must be a RequestPreferences instance")
        if self.extra:
            name = next(iter(self.extra))
            raise ConfigurationError(f"preferences.{name} is not supported in this request context")
        return replace(preferences, **{name: getattr(self, name) for name in self.supplied_fields})


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestOutputExpansionOptions:
    enabled: bool | Unset = UNSET
    multiplier: float | Unset = UNSET
    max_tokens: int | None | Unset = UNSET
    max_expansions: int | Unset = UNSET
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for setting in _SETTINGS:
            if not setting.path.startswith("output_token_expansion."):
                continue
            name = setting.path.removeprefix("output_token_expansion.")
            value = getattr(self, name)
            if value is not UNSET:
                setting.validate(value)
        _freeze_extras(self, _expansion_names())

    @property
    def supplied_fields(self) -> frozenset[str]:
        return frozenset(name for name in _expansion_names() if getattr(self, name) is not UNSET)

    @classmethod
    def from_mapping(cls, value: object, *, path: str = "output_token_expansion") -> Self:
        data = expect_mapping(value, path, error_cls=ConfigurationError)
        known = {name: data[name] for name in _expansion_names() if name in data}
        for name, item in known.items():
            request_setting(f"output_token_expansion.{name}").validate(item, path=f"{path}.{name}")
        return cls(**known, extra={name: item for name, item in data.items() if name not in known})

    def to_config_dict(self) -> dict[str, Any]:
        return {
            **{
                name: mutable_json(getattr(self, name))
                for name in _expansion_names()
                if name in self.supplied_fields
            },
            **cast(dict[str, Any], mutable_json(self.extra)),
        }

    def overlay(self, *higher_priority: RequestOutputExpansionOptions) -> Self:
        result = self
        for higher in higher_priority:
            if not isinstance(higher, RequestOutputExpansionOptions):
                raise ConfigurationError(
                    "output_token_expansion layers must be RequestOutputExpansionOptions"
                )
            result = replace(
                result,
                **{name: getattr(higher, name) for name in higher.supplied_fields},
                extra={**result.extra, **higher.extra},
            )
        return result

    def apply(self, expansion: OutputTokenExpansion) -> OutputTokenExpansion:
        from .request import OutputTokenExpansion

        if not isinstance(expansion, OutputTokenExpansion):
            raise ConfigurationError(
                "output_token_expansion must be an OutputTokenExpansion instance"
            )
        if self.extra:
            name = next(iter(self.extra))
            raise ConfigurationError(
                f"output_token_expansion.{name} is not supported in this request context"
            )
        return replace(expansion, **{name: getattr(self, name) for name in self.supplied_fields})


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestOptions:
    max_output_tokens: int | None | Unset = UNSET
    temperature: float | None | Unset = UNSET
    reasoning_effort: ReasoningEffort | None | Unset = UNSET
    preferences: RequestPreferenceOptions | Unset = UNSET
    output_token_expansion: RequestOutputExpansionOptions | Unset = UNSET
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in _SCALAR_REQUEST_FIELDS:
            value = getattr(self, name)
            if value is not UNSET:
                request_setting(name).validate(value)
        if not isinstance(self.preferences, RequestPreferenceOptions | Unset):
            raise ConfigurationError("preferences must be a RequestPreferenceOptions instance")
        if not isinstance(self.output_token_expansion, RequestOutputExpansionOptions | Unset):
            raise ConfigurationError(
                "output_token_expansion must be a RequestOutputExpansionOptions instance"
            )
        _freeze_extras(self, _ALL_TOP_LEVEL_REQUEST_FIELDS)

    @property
    def supplied_fields(self) -> frozenset[str]:
        return frozenset(
            name for name in _ALL_TOP_LEVEL_REQUEST_FIELDS if getattr(self, name) is not UNSET
        )

    @classmethod
    def from_mapping(
        cls,
        value: object,
        *,
        path: str = "request",
        supported_fields: Collection[str] | None = None,
    ) -> Self:
        data = expect_mapping(value, path, error_cls=ConfigurationError)
        if supported_fields is not None:
            selected = _selected_paths(supported_fields)
            for name in data:
                if name not in selected:
                    raise ConfigurationError(
                        f"{path}.{name} is not supported in this request context"
                    )
        known: dict[str, Any] = {}
        for name in _SCALAR_REQUEST_FIELDS:
            if name in data:
                request_setting(name).validate(data[name], path=f"{path}.{name}")
                known[name] = data[name]
        if "preferences" in data:
            known["preferences"] = RequestPreferenceOptions.from_mapping(
                data["preferences"], path=f"{path}.preferences"
            )
        if "output_token_expansion" in data:
            known["output_token_expansion"] = RequestOutputExpansionOptions.from_mapping(
                data["output_token_expansion"], path=f"{path}.output_token_expansion"
            )
        options = cls(
            **known, extra={name: item for name, item in data.items() if name not in known}
        )
        if supported_fields is not None:
            options.require_supported(supported_fields, path=path)
        return options

    def to_config_dict(self) -> dict[str, Any]:
        data = {
            name: getattr(self, name)
            for name in _SCALAR_REQUEST_FIELDS
            if name in self.supplied_fields
        }
        if not isinstance(self.preferences, Unset):
            data["preferences"] = self.preferences.to_config_dict()
        if not isinstance(self.output_token_expansion, Unset):
            data["output_token_expansion"] = self.output_token_expansion.to_config_dict()
        data.update(cast(dict[str, Any], mutable_json(self.extra)))
        return data

    def overlay(self, *higher_priority: RequestOptions) -> Self:
        result = self
        for higher in higher_priority:
            if not isinstance(higher, RequestOptions):
                raise ConfigurationError("request layers must be RequestOptions")
            updates = {name: getattr(higher, name) for name in higher.supplied_fields}
            if isinstance(result.preferences, RequestPreferenceOptions) and isinstance(
                higher.preferences, RequestPreferenceOptions
            ):
                updates["preferences"] = result.preferences.overlay(higher.preferences)
            if isinstance(
                result.output_token_expansion, RequestOutputExpansionOptions
            ) and isinstance(higher.output_token_expansion, RequestOutputExpansionOptions):
                updates["output_token_expansion"] = result.output_token_expansion.overlay(
                    higher.output_token_expansion
                )
            result = replace(result, **updates, extra={**result.extra, **higher.extra})
        return result

    def unconsumed_paths(
        self, supported_fields: Collection[str] | None = None, *, path: str = "request"
    ) -> tuple[str, ...]:
        selected = _selected_paths(supported_fields)
        unconsumed = [f"{path}.{name}" for name in self.supplied_fields if name not in selected]
        unconsumed.extend(f"{path}.{name}" for name in self.extra)
        if isinstance(self.preferences, RequestPreferenceOptions):
            unconsumed.extend(
                f"{path}.preferences.{name}"
                for name in self.preferences.supplied_fields
                if f"preferences.{name}" not in selected
            )
            unconsumed.extend(f"{path}.preferences.{name}" for name in self.preferences.extra)
        if isinstance(self.output_token_expansion, RequestOutputExpansionOptions):
            unconsumed.extend(
                f"{path}.output_token_expansion.{name}"
                for name in self.output_token_expansion.supplied_fields
                if f"output_token_expansion.{name}" not in selected
            )
            unconsumed.extend(
                f"{path}.output_token_expansion.{name}"
                for name in self.output_token_expansion.extra
            )
        return tuple(sorted(unconsumed))

    def require_supported(
        self, supported_fields: Collection[str] | None = None, *, path: str = "request"
    ) -> Self:
        unconsumed = self.unconsumed_paths(supported_fields, path=path)
        if unconsumed:
            raise ConfigurationError(f"{unconsumed[0]} is not supported in this request context")
        return self

    def apply(self, request: CompletionRequest) -> CompletionRequest:
        from .request import CompletionRequest

        if not isinstance(request, CompletionRequest):
            raise ConfigurationError("request must be a CompletionRequest instance")
        self.require_supported()
        updates: dict[str, Any] = {
            name: getattr(self, name)
            for name in _SCALAR_REQUEST_FIELDS
            if name in self.supplied_fields
        }
        if isinstance(self.preferences, RequestPreferenceOptions):
            updates["preferences"] = self.preferences.apply(request.preferences)
        if isinstance(self.output_token_expansion, RequestOutputExpansionOptions):
            updates["output_token_expansion"] = self.output_token_expansion.apply(
                request.output_token_expansion
            )
        return replace(request, **updates)


def _preference_names() -> tuple[str, ...]:
    return tuple(
        setting.path.removeprefix("preferences.")
        for setting in _SETTINGS
        if setting.path.startswith("preferences.")
    )


def _expansion_names() -> tuple[str, ...]:
    return tuple(
        setting.path.removeprefix("output_token_expansion.")
        for setting in _SETTINGS
        if setting.path.startswith("output_token_expansion.")
    )


def resolve_request_options(
    value: object,
    *,
    env: Mapping[str, str],
    path: str = "request",
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
) -> RequestOptions:
    from .config import interpolate_value

    validate_document(value, source=path, limits=limits)
    data = dict(expect_mapping(value, path, error_cls=ConfigurationError))

    def resolve(item: object, setting: RequestSetting, name: str) -> object:
        if setting.path == "preferences.metadata":
            return item
        expanded = interpolate_value(
            item, name, env=env, max_string_bytes=limits.max_expanded_string_bytes
        )
        if (
            isinstance(item, str)
            and "${" in item
            and setting.kind in {"integer", "number", "boolean"}
        ):
            return parse_json(str(expanded), source=name, limits=limits)
        return expanded

    for name in _SCALAR_REQUEST_FIELDS:
        if name in data:
            data[name] = resolve(data[name], request_setting(name), f"{path}.{name}")
    preferences = data.get("preferences")
    if isinstance(preferences, Mapping):
        resolved_preferences = dict(preferences)
        for name in _preference_names():
            if name in preferences:
                resolved_preferences[name] = resolve(
                    preferences[name],
                    request_setting(f"preferences.{name}"),
                    f"{path}.preferences.{name}",
                )
        data["preferences"] = resolved_preferences
    expansion = data.get("output_token_expansion")
    if isinstance(expansion, Mapping):
        resolved_expansion = dict(expansion)
        for name in _expansion_names():
            if name in expansion:
                resolved_expansion[name] = resolve(
                    expansion[name],
                    request_setting(f"output_token_expansion.{name}"),
                    f"{path}.output_token_expansion.{name}",
                )
        data["output_token_expansion"] = resolved_expansion
    validate_document(data, source=path, limits=limits)
    return RequestOptions.from_mapping(data, path=path)


def _freeze_extras(
    options: RequestOptions | RequestPreferenceOptions | RequestOutputExpansionOptions,
    known: Collection[str],
) -> None:
    extra = _json_mapping(options.extra, "extra")
    for name in extra:
        if name in known:
            raise ConfigurationError(f"extra must not shadow recognized setting {name!r}")
    object.__setattr__(options, "extra", extra)


__all__ = [
    "REASONING_EFFORT_LEVELS",
    "REQUEST_OPTIONS_VERSION",
    "UNSET",
    "ReasoningEffort",
    "RequestOptions",
    "RequestOutputExpansionOptions",
    "RequestPreferenceOptions",
    "RequestSetting",
    "Unset",
    "clamp_reasoning_effort",
    "request_options_schema",
    "request_setting",
    "request_settings",
    "resolve_request_options",
]
