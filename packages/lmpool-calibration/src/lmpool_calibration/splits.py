
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from lmpool.serialization import json_value
from lmpool.validation import freeze_mapping, required_string

from .cases import BenchmarkCase
from .errors import CalibrationError, ReferenceLeakageError


class Split(StrEnum):
    GUIDANCE = "guidance"
    DEVELOPMENT = "development"
    FITTING = "fitting"
    SELECTION = "selection"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class SplitAssignment:
    assignments: Mapping[str, Split]
    seed: int
    algorithm: str = "explicit"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.assignments, Mapping) or not self.assignments:
            raise CalibrationError("split assignment must be a non-empty mapping")
        frozen: dict[str, Split] = {}
        for group_id, split in dict(self.assignments).items():
            required_string(group_id, "split group id", error_cls=CalibrationError)
            if not isinstance(split, Split):
                raise CalibrationError("split assignment values must be Split members")
            frozen[group_id] = split
        object.__setattr__(
            self, "assignments", freeze_mapping(frozen, "assignments", error_cls=CalibrationError)
        )
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise CalibrationError("split assignment seed must be an integer")
        required_string(self.algorithm, "split algorithm", error_cls=CalibrationError)
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "split.metadata", error_cls=CalibrationError),
        )

    def split_of(self, group_id: str) -> Split:
        try:
            return self.assignments[group_id]
        except KeyError as exc:
            raise CalibrationError(f"group {group_id!r} has no split assignment") from exc

    def groups_in(self, split: Split) -> tuple[str, ...]:
        return tuple(sorted(group for group, value in self.assignments.items() if value is split))

    def document(self) -> dict[str, Any]:
        return {
            "assignments": {
                group: split.value for group, split in sorted(self.assignments.items())
            },
            "seed": self.seed,
            "algorithm": self.algorithm,
            "metadata": json_value(self.metadata),
        }


def grouped_split(
    groups: Mapping[Split, Sequence[str]], *, seed: int, algorithm: str = "explicit"
) -> SplitAssignment:
    assignments: dict[str, Split] = {}
    for split, group_ids in groups.items():
        if not isinstance(split, Split):
            raise CalibrationError("grouped_split keys must be Split members")
        for group_id in group_ids:
            if group_id in assignments:
                raise ReferenceLeakageError(f"group {group_id!r} assigned to multiple splits")
            assignments[group_id] = split
    return SplitAssignment(assignments, seed=seed, algorithm=algorithm)


def assert_group_integrity(cases: Sequence[BenchmarkCase], assignment: SplitAssignment) -> None:
    for case in cases:
        assignment.split_of(case.group_id)


def assert_no_split_leakage(cases: Sequence[BenchmarkCase], assignment: SplitAssignment) -> None:
    seen: dict[tuple[Any, ...], Split] = {}
    for case in cases:
        split = assignment.split_of(case.group_id)
        key = case.content_key()
        prior = seen.get(key)
        if prior is not None and prior is not split:
            raise ReferenceLeakageError(
                f"case {case.id!r} content leaks across {prior.value} and {split.value}"
            )
        seen[key] = split


def assert_no_guidance_leakage(
    cases: Sequence[BenchmarkCase], guidance_content_hashes: Sequence[str]
) -> None:
    guidance = set(guidance_content_hashes)
    if not guidance:
        return
    for case in cases:
        hashes = {case.input_hash, *(receipt.content_hash for receipt in case.candidates)}
        overlap = hashes & guidance
        if overlap:
            raise ReferenceLeakageError(f"case {case.id!r} shares content with a guidance example")


__all__ = [
    "Split",
    "SplitAssignment",
    "assert_group_integrity",
    "assert_no_guidance_leakage",
    "assert_no_split_leakage",
    "grouped_split",
]
