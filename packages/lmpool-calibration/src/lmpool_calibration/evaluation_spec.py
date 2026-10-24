
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Self

from lmpool.serialization import json_value
from lmpool.validation import expect_mapping, expect_sequence, freeze_mapping, required_string

from .errors import CalibrationError
from .manifest import EvidenceManifest, parse_evidence_manifest
from .splits import Split
from .uncertainty import ResamplingSpec, parse_resampling_spec


@dataclass(frozen=True, slots=True)
class EvaluationSpec:
    split: Split | None = None
    slices: tuple[str, ...] = ()
    manifest: EvidenceManifest | None = None
    resampling: ResamplingSpec | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.split is not None and not isinstance(self.split, Split):
            raise CalibrationError("spec.split must be a Split or None")
        expect_sequence(self.slices, "spec.slices", error_cls=CalibrationError)
        if self.manifest is not None and not isinstance(self.manifest, EvidenceManifest):
            raise CalibrationError("spec.manifest must be an EvidenceManifest or None")
        if self.resampling is not None and not isinstance(self.resampling, ResamplingSpec):
            raise CalibrationError("spec.resampling must be a ResamplingSpec or None")
        slices = tuple(
            required_string(key, "spec slice key", error_cls=CalibrationError)
            for key in self.slices
        )
        if len(set(slices)) != len(slices):
            raise CalibrationError("spec slice keys must be unique")
        object.__setattr__(self, "slices", slices)
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "spec.metadata", error_cls=CalibrationError),
        )

    def document(self) -> dict[str, Any]:
        return {
            "resampling": None if self.resampling is None else self.resampling.document(),
            "split": None if self.split is None else self.split.value,
            "slices": list(self.slices),
            "manifest": None if self.manifest is None else self.manifest.document(),
            "metadata": json_value(self.metadata),
        }

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        data = expect_mapping(value, "evaluation", error_cls=CalibrationError)
        if data.keys() - {"split", "slices", "manifest", "resampling", "metadata"}:
            raise CalibrationError("evaluation contains unsupported fields")
        try:
            split = None if data.get("split") is None else Split(data["split"])
        except (ValueError, TypeError) as exc:
            raise CalibrationError("evaluation.split must name a declared Split") from exc
        return cls(
            split=split,
            slices=data.get("slices", ()),
            manifest=None
            if data.get("manifest") is None
            else parse_evidence_manifest(
                expect_mapping(data["manifest"], "evaluation.manifest", error_cls=CalibrationError)
            ),
            resampling=None
            if data.get("resampling") is None
            else parse_resampling_spec(
                expect_mapping(
                    data["resampling"], "evaluation.resampling", error_cls=CalibrationError
                )
            ),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "split": {
                    "type": ["string", "null"],
                    "enum": [None, *[s.value for s in Split]],
                    "default": None,
                },
                "slices": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "uniqueItems": True,
                    "default": [],
                },
                "manifest": {"type": ["object", "null"], "default": None},
                "resampling": {
                    **ResamplingSpec.schema(),
                    "type": ["object", "null"],
                    "default": None,
                },
                "metadata": {"type": "object", "default": {}},
            },
        }
