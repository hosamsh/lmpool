
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from lmpool.serialization import json_value
from lmpool.validation import freeze_mapping

from lmpool_runs._shared import RunIntegrityError
from lmpool_runs.envelope import CompilerIdentity, WorkloadEnvelope
from lmpool_runs.graph_jobs import GraphNodeRunView
from lmpool_runs.stopping import ExclusionView
from lmpool_runs.views import BallotView, PartView, RunView, WorkStatus, WorkUnitView


def _output_hash(output: str | None) -> str | None:
    return None if output is None else hashlib.sha256(output.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PartEvidence:
    part_id: str
    status: str
    output_revision: int
    output_hash: str | None
    cost: Decimal

    def document(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id,
            "status": self.status,
            "output_revision": self.output_revision,
            "output_hash": self.output_hash,
            "cost": str(self.cost),
        }


@dataclass(frozen=True, slots=True)
class UnitEvidence:
    unit_id: str
    part_id: str
    model_name: str | None
    provider: str | None
    cost: Decimal

    def document(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "part_id": self.part_id,
            "model_name": self.model_name,
            "provider": self.provider,
            "cost": str(self.cost),
        }


@dataclass(frozen=True, slots=True)
class ChildAssociation:
    node_id: str
    child_run_id: str
    input_fingerprint: str

    def document(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "child_run_id": self.child_run_id,
            "input_fingerprint": self.input_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class EvidenceSnapshot:
    run_id: str
    kind: str
    status: str
    generation: int
    compiler: CompilerIdentity
    resolved_document: Mapping[str, Any]
    semantic_identity: Mapping[str, Any]
    captured_at: str
    parts: tuple[PartEvidence, ...]
    accepted_units: tuple[UnitEvidence, ...]
    ballots: tuple[Mapping[str, Any], ...]
    exclusions: tuple[Mapping[str, Any], ...]
    children: tuple[ChildAssociation, ...]

    def __post_init__(self) -> None:
        for name in ("resolved_document", "semantic_identity"):
            object.__setattr__(
                self, name, freeze_mapping(getattr(self, name), name, error_cls=RunIntegrityError)
            )
        for name in ("ballots", "exclusions"):
            object.__setattr__(
                self,
                name,
                tuple(
                    freeze_mapping(value, name, error_cls=RunIntegrityError)
                    for value in getattr(self, name)
                ),
            )

    def document(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "kind": self.kind,
            "status": self.status,
            "generation": self.generation,
            "compiler": self.compiler.to_json(),
            "resolved_document": json_value(self.resolved_document),
            "semantic_identity": json_value(self.semantic_identity),
            "captured_at": self.captured_at,
            "parts": [part.document() for part in self.parts],
            "accepted_units": [unit.document() for unit in self.accepted_units],
            "ballots": [json_value(ballot) for ballot in self.ballots],
            "exclusions": [json_value(exclusion) for exclusion in self.exclusions],
            "children": [child.document() for child in self.children],
        }


def build_evidence_snapshot(
    run: RunView,
    envelope: WorkloadEnvelope,
    parts: Sequence[PartView],
    units: Sequence[WorkUnitView],
    ballots: Sequence[BallotView],
    exclusions: Sequence[ExclusionView],
    children: Sequence[GraphNodeRunView],
) -> EvidenceSnapshot:
    generation = run.generation
    for part in parts:
        if part.output is not None and part.generation != generation:
            raise RunIntegrityError("evidence snapshot joins mixed part generations")
    for ballot in ballots:
        if ballot.generation != generation:
            raise RunIntegrityError("evidence snapshot joins mixed ballot generations")
    accepted_units = tuple(unit for unit in units if unit.status is WorkStatus.SUCCEEDED)
    part_by_id = {part.part_id: part for part in parts}
    for unit in accepted_units:
        part = part_by_id.get(unit.part_id)
        if part is None or unit.generation > generation or unit.output is None:
            raise RunIntegrityError("evidence snapshot has an invalid accepted unit association")
        if part.output is not None and part.status is WorkStatus.SUCCEEDED:
            if not any(
                other.part_id == part.part_id and other.output == part.output
                for other in accepted_units
            ):
                raise RunIntegrityError("evidence snapshot has no unit for accepted part output")
    for ballot in ballots:
        part = part_by_id.get(ballot.part_id)
        if part is None or part.output is None or part.status is not WorkStatus.SUCCEEDED:
            raise RunIntegrityError("evidence snapshot ballot has no accepted part output")
    return EvidenceSnapshot(
        run_id=run.run_id,
        kind=run.kind,
        status=run.status.value,
        generation=generation,
        compiler=envelope.compiler,
        resolved_document=envelope.resolved_document,
        semantic_identity=envelope.semantic_identity,
        captured_at=envelope.captured_at,
        parts=tuple(
            PartEvidence(
                part.part_id,
                part.status.value,
                part.output_revision,
                _output_hash(part.output),
                part.cost,
            )
            for part in parts
        ),
        accepted_units=tuple(
            UnitEvidence(unit.unit_id, unit.part_id, unit.model_name, unit.provider, unit.cost)
            for unit in accepted_units
        ),
        ballots=tuple(
            {
                **ballot.payload,
                "source_run_id": run.run_id,
                "generation": ballot.generation,
                "part_id": ballot.part_id,
                "output_revision": part_by_id[ballot.part_id].output_revision,
                "output_hash": _output_hash(part_by_id[ballot.part_id].output),
            }
            for ballot in ballots
        ),
        exclusions=tuple(exclusion.document() for exclusion in exclusions),
        children=tuple(
            ChildAssociation(child.node_id, child.child_run_id, child.input_fingerprint)
            for child in children
        ),
    )


__all__ = [
    "ChildAssociation",
    "EvidenceSnapshot",
    "PartEvidence",
    "UnitEvidence",
    "build_evidence_snapshot",
]
