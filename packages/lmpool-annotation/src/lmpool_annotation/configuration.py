
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Self

from lmpool.errors import ConfigurationError
from lmpool.validation import expect_mapping, require_finite_number, require_positive_int


@dataclass(frozen=True, slots=True)
class AnnotationBatchingPolicy:
    capacity_fraction: float = 0.9
    batch_input_tokens: int | None = None
    hard_record_tokens: int | None = None
    max_records: int | None = None
    oversized_record: str = "error"

    def __post_init__(self) -> None:
        require_finite_number(
            self.capacity_fraction,
            "batching.capacity_fraction",
            error_cls=ConfigurationError,
            exclusive_minimum=0,
        )
        if self.capacity_fraction > 1:
            raise ConfigurationError("batching.capacity_fraction must be at most 1")
        for name in ("batch_input_tokens", "hard_record_tokens", "max_records"):
            value = getattr(self, name)
            if value is not None:
                require_positive_int(value, f"batching.{name}", error_cls=ConfigurationError)
        if self.oversized_record not in {"error", "truncate"}:
            raise ConfigurationError("batching.oversized_record must be error or truncate")

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        data = expect_mapping(value, "job.batching", error_cls=ConfigurationError)
        unknown = sorted(data.keys() - {item.name for item in fields(cls)})
        if unknown:
            raise ConfigurationError(
                f"job.batching contains unsupported fields: {', '.join(unknown)}"
            )
        return cls(**data)

    def to_config_dict(self) -> dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    def schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "capacity_fraction": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 1,
                    "default": 0.9,
                },
                **{
                    name: {"type": ["integer", "null"], "minimum": 1, "default": None}
                    for name in ("batch_input_tokens", "hard_record_tokens", "max_records")
                },
                "oversized_record": {"enum": ["error", "truncate"], "default": "error"},
            },
        }


@dataclass(frozen=True, slots=True)
class AnnotationValidationPolicy:
    allow_extra_annotations: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_extra_annotations) is not bool:
            raise ConfigurationError("validation.allow_extra_annotations must be a boolean")

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        data = expect_mapping(value, "job.validation", error_cls=ConfigurationError)
        if data.keys() - {"allow_extra_annotations"}:
            raise ConfigurationError("job.validation contains unsupported fields")
        return cls(**data)

    @classmethod
    def schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {"allow_extra_annotations": {"type": "boolean", "default": False}},
        }
