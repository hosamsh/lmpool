
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from lmpool.validation import expect_mapping, require_finite_number

from .errors import CalibrationError


@dataclass(frozen=True, slots=True)
class TemperatureFitOptions:
    logit_clip: float = 1e-4
    bounds: tuple[float, float] = (0.05, 50.0)

    def __post_init__(self) -> None:
        require_finite_number(
            self.logit_clip, "temperature.logit_clip", error_cls=CalibrationError, minimum=0
        )
        if self.logit_clip >= 0.5:
            raise CalibrationError("temperature.logit_clip must lie within [0, 0.5)")
        if (
            isinstance(self.bounds, (str, bytes))
            or not isinstance(self.bounds, Sequence)
            or len(self.bounds) != 2
        ):
            raise CalibrationError("temperature.bounds must contain two positive finite numbers")
        for value in self.bounds:
            require_finite_number(
                value, "temperature.bounds", error_cls=CalibrationError, exclusive_minimum=0
            )
        if self.bounds[0] >= self.bounds[1]:
            raise CalibrationError("temperature.bounds must be strictly increasing")
        object.__setattr__(self, "bounds", (float(self.bounds[0]), float(self.bounds[1])))

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        data = expect_mapping(value, "temperature", error_cls=CalibrationError)
        if data.keys() - {"logit_clip", "bounds"}:
            raise CalibrationError("temperature contains unsupported fields")
        return cls(**data)

    def document(self) -> dict[str, Any]:
        return {"logit_clip": self.logit_clip, "bounds": list(self.bounds)}

    @classmethod
    def schema(cls) -> Mapping[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "logit_clip": {
                    "type": "number",
                    "minimum": 0,
                    "exclusiveMaximum": 0.5,
                    "default": 1e-4,
                },
                "bounds": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {"type": "number", "exclusiveMinimum": 0},
                    "default": [0.05, 50.0],
                },
            },
        }


DEFAULT_TEMPERATURE_FIT_OPTIONS = TemperatureFitOptions()
