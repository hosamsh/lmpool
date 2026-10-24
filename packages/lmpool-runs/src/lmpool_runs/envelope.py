
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from lmpool.serialization import canonical_hash

from lmpool_runs._semantics import _jsonable
from lmpool_runs.errors import WorkloadEnvelopeError

WORKLOAD_ENVELOPE_VERSION = 3


@dataclass(frozen=True, slots=True)
class CompilerIdentity:
    name: str
    contract_version: int

    def to_json(self) -> Mapping[str, Any]:
        return {"name": self.name, "contract_version": self.contract_version}

    @classmethod
    def from_json(cls, value: object) -> CompilerIdentity:
        if not isinstance(value, Mapping):
            raise WorkloadEnvelopeError("envelope compiler identity must be a mapping")
        data = cast(Mapping[str, Any], value)
        name = data.get("name")
        version = data.get("contract_version")
        if not isinstance(name, str) or not name:
            raise WorkloadEnvelopeError(
                "envelope compiler identity.name must be a non-empty string"
            )
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise WorkloadEnvelopeError(
                "envelope compiler identity.contract_version must be a positive integer"
            )
        return cls(name=name, contract_version=version)


@dataclass(frozen=True, slots=True)
class WorkloadEnvelope:
    kind: str
    compiler: CompilerIdentity
    resolved_document: Mapping[str, Any]
    semantic_identity: Mapping[str, Any]
    validator_id: str | None = None
    dependency_materializer_id: str | None = None
    ballot_extractor_id: str | None = None
    provenance: tuple[Mapping[str, str], ...] = ()
    captured_at: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind:
            raise WorkloadEnvelopeError("envelope kind must be a non-empty string")
        if not isinstance(self.resolved_document, Mapping) or not self.resolved_document:
            raise WorkloadEnvelopeError("envelope resolved_document must be a non-empty mapping")
        if not isinstance(self.semantic_identity, Mapping):
            raise WorkloadEnvelopeError("envelope semantic_identity must be a mapping")
        if self.validator_id is not None and not isinstance(self.validator_id, str):
            raise WorkloadEnvelopeError("envelope validator_id must be a string or null")
        if self.dependency_materializer_id is not None and not isinstance(
            self.dependency_materializer_id, str
        ):
            raise WorkloadEnvelopeError(
                "envelope dependency_materializer_id must be a string or null"
            )
        if self.ballot_extractor_id is not None and not isinstance(self.ballot_extractor_id, str):
            raise WorkloadEnvelopeError("envelope ballot_extractor_id must be a string or null")

    def to_json(self) -> str:
        payload = {
            "envelope_version": WORKLOAD_ENVELOPE_VERSION,
            "kind": self.kind,
            "compiler": self.compiler.to_json(),
            "resolved_document": _jsonable(self.resolved_document),
            "semantic_identity": _jsonable(self.semantic_identity),
            "validator_id": self.validator_id,
            "dependency_materializer_id": self.dependency_materializer_id,
            "ballot_extractor_id": self.ballot_extractor_id,
            "provenance": [dict(item) for item in self.provenance],
            "captured_at": self.captured_at,
        }
        return json.dumps(payload)

    @classmethod
    def from_json(cls, raw: str) -> WorkloadEnvelope:
        if not isinstance(raw, str):
            raise WorkloadEnvelopeError("workload envelope must be a JSON string")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise WorkloadEnvelopeError(f"workload envelope is not valid JSON: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise WorkloadEnvelopeError("workload envelope must be a JSON object")
        version = payload.get("envelope_version")
        if version != WORKLOAD_ENVELOPE_VERSION:
            raise WorkloadEnvelopeError(
                f"workload envelope version {version!r} is unsupported; "
                f"this lmpool build requires version {WORKLOAD_ENVELOPE_VERSION}"
            )
        kind = payload.get("kind")
        if not isinstance(kind, str) or not kind:
            raise WorkloadEnvelopeError("envelope kind must be a non-empty string")
        document = payload.get("resolved_document")
        if not isinstance(document, Mapping) or not document:
            raise WorkloadEnvelopeError("envelope resolved_document must be a non-empty mapping")
        semantic = payload.get("semantic_identity")
        if not isinstance(semantic, Mapping):
            raise WorkloadEnvelopeError("envelope semantic_identity must be a mapping")
        provenance_raw = payload.get("provenance", ())
        if not isinstance(provenance_raw, (list, tuple)):
            raise WorkloadEnvelopeError("envelope provenance must be a sequence")
        provenance: list[Mapping[str, str]] = []
        for item in provenance_raw:
            if not isinstance(item, Mapping):
                raise WorkloadEnvelopeError("envelope provenance entries must be mappings")
            provenance.append({str(key): str(value) for key, value in item.items()})
        return cls(
            kind=kind,
            compiler=CompilerIdentity.from_json(payload.get("compiler")),
            resolved_document=dict(document),
            semantic_identity=dict(semantic),
            validator_id=payload.get("validator_id"),
            dependency_materializer_id=payload.get("dependency_materializer_id"),
            ballot_extractor_id=payload.get("ballot_extractor_id"),
            provenance=tuple(provenance),
            captured_at=str(payload.get("captured_at", "")),
        )

    def fingerprint(self) -> str:
        return canonical_hash(_jsonable(self.to_json()))


__all__ = [
    "WORKLOAD_ENVELOPE_VERSION",
    "CompilerIdentity",
    "WorkloadEnvelope",
]
