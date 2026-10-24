
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from lmpool.errors import ConfigurationError
from lmpool.serialization import json_value
from lmpool.validation import freeze_mapping, require_positive_int


@dataclass(frozen=True, slots=True)
class ExecutionSpec:
    stop_after_accepted: int | None = None
    max_parallel_parts: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("stop_after_accepted", "max_parallel_parts"):
            value = getattr(self, name)
            if value is not None:
                require_positive_int(value, f"execution.{name}", error_cls=ConfigurationError)
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "execution metadata", error_cls=ConfigurationError),
        )

    def document(self) -> dict[str, Any]:
        result = dict(self.metadata)
        if self.stop_after_accepted is not None:
            result["stop_after_accepted"] = self.stop_after_accepted
        if self.max_parallel_parts is not None:
            result["max_parallel_parts"] = self.max_parallel_parts
        return result


@dataclass(frozen=True, slots=True)
class AcceptedResultTarget:
    count: int
    part_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        require_positive_int(self.count, "accepted result target", error_cls=ConfigurationError)
        if isinstance(self.part_ids, (str, bytes)):
            raise ConfigurationError("accepted result target requires a sequence of part ids")
        ids = tuple(self.part_ids)
        if (
            not ids
            or any(not isinstance(value, str) or not value for value in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ConfigurationError("accepted result target requires unique non-empty part ids")
        if self.count > len(ids):
            raise ConfigurationError(
                "stop_after_accepted exceeds the number of eligible provider parts"
            )
        object.__setattr__(self, "part_ids", ids)

    def document(self) -> dict[str, Any]:
        return {"count": self.count, "part_ids": list(self.part_ids)}


@dataclass(frozen=True, slots=True)
class AcceptedResultEvidence:
    part_id: str
    output_revision: int
    output_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.part_id, str) or not self.part_id:
            raise ConfigurationError("accepted evidence requires a part id")
        require_positive_int(
            self.output_revision, "accepted output revision", error_cls=ConfigurationError
        )
        if (
            not isinstance(self.output_fingerprint, str)
            or len(self.output_fingerprint) != 64
            or any(char not in "0123456789abcdef" for char in self.output_fingerprint)
        ):
            raise ConfigurationError("accepted output fingerprint must be a SHA-256 hex digest")


class ExclusionReason(StrEnum):
    ACCEPTED_TARGET_MET = "accepted_target_met"


@dataclass(frozen=True, slots=True)
class ExclusionView:
    part_id: str
    generation: int
    decided_generation: int
    reason: ExclusionReason
    target: AcceptedResultTarget
    accepted: tuple[AcceptedResultEvidence, ...]
    occurred_at: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.part_id, str)
            or not self.part_id
            or not isinstance(self.reason, ExclusionReason)
            or not isinstance(self.target, AcceptedResultTarget)
        ):
            raise ConfigurationError("exclusion requires a part id, reason and typed target")
        for name in ("generation", "decided_generation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigurationError(f"exclusion {name} must be a non-negative integer")
        if self.decided_generation > self.generation:
            raise ConfigurationError("exclusion decision cannot come from a future generation")
        accepted = tuple(self.accepted)
        if any(not isinstance(value, AcceptedResultEvidence) for value in accepted):
            raise ConfigurationError("exclusion requires typed accepted evidence")
        ids = {value.part_id for value in accepted}
        if (
            len(ids) != len(accepted)
            or len(ids) < self.target.count
            or not ids.issubset(self.target.part_ids)
        ):
            raise ConfigurationError("exclusion evidence does not satisfy its accepted target")
        object.__setattr__(self, "accepted", accepted)

    def document(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id,
            "generation": self.generation,
            "decided_generation": self.decided_generation,
            "reason": self.reason.value,
            "target": self.target.document(),
            "accepted": json_value(self.accepted),
            "occurred_at": self.occurred_at,
        }


@dataclass(frozen=True, slots=True)
class AcceptanceProgress:
    target: int
    accepted_part_ids: tuple[str, ...]
    excluded_part_ids: tuple[str, ...]

    @property
    def target_met(self) -> bool:
        return len(self.accepted_part_ids) >= self.target

    def document(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "accepted_count": len(self.accepted_part_ids),
            "accepted_part_ids": list(self.accepted_part_ids),
            "target_met": self.target_met,
            "excluded_part_ids": list(self.excluded_part_ids),
        }


def acceptance_progress(
    target: AcceptedResultTarget | None,
    accepted_part_ids: Sequence[str],
    exclusions: Sequence[ExclusionView],
) -> AcceptanceProgress | None:
    if target is None:
        return None
    return AcceptanceProgress(
        target.count,
        tuple(sorted(set(accepted_part_ids) & set(target.part_ids))),
        tuple(sorted(value.part_id for value in exclusions)),
    )
