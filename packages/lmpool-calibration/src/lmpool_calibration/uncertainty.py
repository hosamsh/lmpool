
from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .errors import CalibrationError

_ALGORITHM = "percentile_group_bootstrap"
_ASSUMPTION = "independent declared groups"


@dataclass(frozen=True, slots=True)
class ResamplingSpec:
    seed: int = 0
    samples: int = 1000
    confidence: float = 0.95
    min_groups: int = 2

    def __post_init__(self) -> None:
        for name in ("seed", "samples", "min_groups"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise CalibrationError(f"resampling {name} must be an integer")
        if self.samples < 1 or self.min_groups < 2:
            raise CalibrationError("resampling requires positive samples and at least two groups")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not 0 < self.confidence < 1
        ):
            raise CalibrationError("resampling confidence must be a number within (0, 1)")

    def document(self) -> dict[str, Any]:
        return {
            "algorithm": _ALGORITHM,
            "seed": self.seed,
            "samples": self.samples,
            "confidence": self.confidence,
            "min_groups": self.min_groups,
            "assumption": _ASSUMPTION,
        }

    @classmethod
    def schema(cls) -> dict[str, Any]:
        defaults = cls()
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "seed": {"type": "integer", "default": defaults.seed},
                "samples": {"type": "integer", "minimum": 1, "default": defaults.samples},
                "confidence": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "exclusiveMaximum": 1,
                    "default": defaults.confidence,
                },
                "min_groups": {"type": "integer", "minimum": 2, "default": defaults.min_groups},
                "algorithm": {"const": _ALGORITHM},
                "assumption": {"const": _ASSUMPTION},
            },
        }


def parse_resampling_spec(document: Mapping[str, Any]) -> ResamplingSpec:
    if not isinstance(document, Mapping):
        raise CalibrationError("resampling must be a mapping")
    settings = {"seed", "samples", "confidence", "min_groups"}
    known = settings | {"algorithm", "assumption"}
    unknown = sorted(str(key) for key in document if key not in known)
    if unknown:
        raise CalibrationError("resampling has unknown settings: " + ", ".join(unknown))
    if document.get("algorithm", _ALGORITHM) != _ALGORITHM:
        raise CalibrationError(f"resampling algorithm must be {_ALGORITHM}")
    if document.get("assumption", _ASSUMPTION) != _ASSUMPTION:
        raise CalibrationError(f"resampling assumption must be {_ASSUMPTION!r}")
    return ResamplingSpec(**{key: document[key] for key in sorted(settings) if key in document})


def grouped_interval(rows: Sequence[tuple[str, float]], spec: ResamplingSpec) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for group, value in rows:
        if not math.isfinite(value):
            raise CalibrationError("bootstrap observations must be finite")
        grouped[group].append(value)
    result = {**spec.document(), "groups": len(grouped), "observations": len(rows)}
    if len(grouped) < spec.min_groups:
        return {**result, "lower": None, "upper": None, "reason": "insufficient independent groups"}
    groups = [grouped[key] for key in sorted(grouped)]
    rng = random.Random(spec.seed)
    draws: list[float] = []
    for _ in range(spec.samples):
        selected = [rng.choice(groups) for _ in groups]
        draws.append(sum(sum(group) for group in selected) / sum(len(group) for group in selected))
    draws.sort()
    tail = (1 - spec.confidence) / 2
    return {
        **result,
        "lower": draws[int(tail * (len(draws) - 1))],
        "upper": draws[int((1 - tail) * (len(draws) - 1))],
        "reason": "",
    }
