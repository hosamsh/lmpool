
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self

from .errors import ConfigurationError
from .validation import expect_mapping, require_non_empty_string


@dataclass(frozen=True, slots=True)
class ReductionOptions:
    instructions: str

    def __post_init__(self) -> None:
        require_non_empty_string(
            self.instructions, "reduction.instructions", error_cls=ConfigurationError
        )

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        data = expect_mapping(value, "reduction", error_cls=ConfigurationError)
        if data.keys() - {"instructions"} or "instructions" not in data:
            raise ConfigurationError("reduction requires only a non-empty instructions field")
        return cls(data["instructions"])

    @classmethod
    def schema(cls) -> dict[str, Any]:
        return {
            "type": ["object", "null"],
            "properties": {"instructions": {"type": "string", "minLength": 1}},
            "required": ["instructions"],
            "additionalProperties": False,
        }


def reduce_header(part_id: str, instructions: str | None = None) -> str:
    if instructions is not None:
        return f"{instructions}\nPart: {part_id!r}."
    return (
        "Combine the following chunk outputs into one final response for "
        f"part {part_id!r}. Preserve the user's requested format "
        "and remove duplication."
    )
