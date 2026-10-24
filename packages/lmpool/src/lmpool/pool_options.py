
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Self

from .errors import ConfigurationError
from .validation import expect_mapping, freeze_mapping, require_finite_number, require_positive_int


@dataclass(frozen=True, slots=True, kw_only=True)
class _Options:
    extra: Mapping[str, Any] = field(default_factory=dict)

    def require_supported(self) -> Self:
        if self.extra:
            raise ConfigurationError(
                f"{type(self).__name__} contains unsupported fields: "
                f"{', '.join(sorted(self.extra))}"
            )
        return self

    def _freeze(self) -> None:
        object.__setattr__(
            self, "extra", freeze_mapping(self.extra, "policy extra", error_cls=ConfigurationError)
        )

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        data = expect_mapping(value, cls.__name__, error_cls=ConfigurationError)
        names = {item.name for item in fields(cls) if item.name != "extra"}
        return cls(
            **{key: item for key, item in data.items() if key in names},
            extra={key: item for key, item in data.items() if key not in names},
        )

    @classmethod
    def schema(cls) -> Mapping[str, Any]:
        properties: dict[str, Any] = {}
        for item in fields(cls):
            if item.name == "extra":
                continue
            properties[item.name] = {
                "type": "integer" if isinstance(item.default, int) else "number",
                "exclusiveMinimum": 0,
                "default": item.default,
                "x-owner": "lmpool",
                "x-capture": "execution-policy",
                "x-merge": "replace",
                "x-unit": "seconds"
                if item.name.endswith("seconds")
                else "tokens"
                if item.name.endswith("tokens")
                else "levels",
            }
        return {"type": "object", "properties": properties, "additionalProperties": False}


@dataclass(frozen=True, slots=True)
class PoolExecutionConfig(_Options):
    capacity_wait_timeout_seconds: float = 60.0

    def __post_init__(self) -> None:
        self._freeze()
        require_finite_number(
            self.capacity_wait_timeout_seconds,
            "execution.capacity_wait_timeout_seconds",
            error_cls=ConfigurationError,
            exclusive_minimum=0,
        )


@dataclass(frozen=True, slots=True)
class PoolPlanningConfig(_Options):
    max_reduce_levels: int = 2

    def __post_init__(self) -> None:
        self._freeze()
        require_positive_int(
            self.max_reduce_levels, "planning.max_reduce_levels", error_cls=ConfigurationError
        )


@dataclass(frozen=True, slots=True)
class DecisionDefaults(_Options):
    output_reserve_tokens: int = 256

    def __post_init__(self) -> None:
        self._freeze()
        require_positive_int(
            self.output_reserve_tokens,
            "decision_defaults.output_reserve_tokens",
            error_cls=ConfigurationError,
        )
