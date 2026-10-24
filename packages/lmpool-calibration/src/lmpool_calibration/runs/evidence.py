
from __future__ import annotations

from typing import Any

from lmpool_adjudication import parse_ballot_evidence
from lmpool_runs import EvidenceSnapshot

from lmpool_calibration import Benchmark, CalibrationError
from lmpool_calibration.manifest import manifest_from_slots

from ._shared import mapping


def calibration_evidence_bundle(snapshot: EvidenceSnapshot, benchmark: Benchmark) -> dict[str, Any]:
    semantics = mapping(snapshot.semantic_identity.get("compiler_semantics"), "compiler semantics")
    slots = semantics.get("expected_slots", ())
    if not slots:
        raise CalibrationError("snapshot has no declared judging slots")
    part_by_id = {part.part_id: part for part in snapshot.parts}
    documents = []
    for slot in slots:
        document = dict(mapping(slot, "expected_slot"))
        part = part_by_id.get(document.get("ballot_id", ""))
        if document.get("status") != "recused" and part is not None:
            document["status"] = (
                "recorded"
                if part.output_hash is not None
                else "excluded"
                if part.status == "excluded"
                else "failed"
                if part.status == "failed"
                else "missing"
            )
        documents.append(document)
    manifest = manifest_from_slots(benchmark, tuple(documents))
    for ballot in snapshot.ballots:
        parse_ballot_evidence(ballot)
    return {
        "benchmark_fingerprint": benchmark.fingerprint,
        "manifest": manifest.document(),
        "evidence": snapshot.document()["ballots"],
        "snapshot": snapshot.document(),
    }
