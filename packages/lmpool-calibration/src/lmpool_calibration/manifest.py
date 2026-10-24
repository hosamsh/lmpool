
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lmpool.serialization import json_value
from lmpool.validation import expect_mapping, expect_sequence, freeze_mapping, required_string
from lmpool_adjudication import ModelIdentity, PresentationOrder

from .benchmark import Benchmark
from .errors import CalibrationError


@dataclass(frozen=True, slots=True)
class ExpectedSlot:
    case_id: str
    judge_id: str
    identity: ModelIdentity
    order: PresentationOrder
    status: str = "missing"
    reason: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    trial_id: str = "default"

    def __post_init__(self) -> None:
        for key in ("case_id", "judge_id", "trial_id"):
            required_string(getattr(self, key), key, error_cls=CalibrationError)
        if not isinstance(self.identity, ModelIdentity) or not isinstance(
            self.order, PresentationOrder
        ):
            raise CalibrationError("expected slot requires typed identity and order")
        if self.status not in {
            "missing",
            "recorded",
            "failed",
            "excluded",
            "recused",
            "ineligible",
        }:
            raise CalibrationError("invalid expected slot status")
        if not isinstance(self.reason, str) or (not self.eligible and not self.reason):
            raise CalibrationError("ineligible slots require a reason")
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "slot.metadata", error_cls=CalibrationError),
        )

    @property
    def eligible(self) -> bool:
        return self.status not in {"recused", "ineligible"}

    def document(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "judge_id": self.judge_id,
            "identity": {"provider": self.identity.provider, "model": self.identity.model},
            "trial_id": self.trial_id,
            "order": self.order.value,
            "status": self.status,
            "reason": self.reason,
            "metadata": json_value(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class EvidenceManifest:
    benchmark_fingerprint: str
    slots: tuple[ExpectedSlot, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required_string(
            self.benchmark_fingerprint, "manifest.benchmark_fingerprint", error_cls=CalibrationError
        )
        slots = tuple(self.slots)
        if any(not isinstance(slot, ExpectedSlot) for slot in slots):
            raise CalibrationError("manifest slots must be ExpectedSlot values")
        keys = [(slot.case_id, slot.judge_id, slot.order, slot.trial_id) for slot in slots]
        if len(set(keys)) != len(keys):
            raise CalibrationError("duplicate expected observation slot")
        object.__setattr__(self, "slots", slots)
        object.__setattr__(
            self,
            "metadata",
            freeze_mapping(self.metadata, "manifest.metadata", error_cls=CalibrationError),
        )

    @classmethod
    def for_judges(
        cls, benchmark: Benchmark, judges: Mapping[str, ModelIdentity]
    ) -> EvidenceManifest:
        return cls(
            benchmark.fingerprint,
            tuple(
                ExpectedSlot(case.id, judge_id, identity, order)
                for case in benchmark.cases
                for judge_id, identity in judges.items()
                for order in PresentationOrder
            ),
        )

    def validate(self, benchmark: Benchmark, case_ids: Sequence[str] | None = None) -> None:
        if self.benchmark_fingerprint != benchmark.fingerprint:
            raise CalibrationError("manifest does not bind this benchmark")
        judges = {(slot.judge_id, slot.trial_id) for slot in self.slots}
        benchmark_ids = {case.id for case in benchmark.cases}
        selected = benchmark_ids if case_ids is None else set(case_ids)
        if not selected <= benchmark_ids or any(
            slot.case_id not in benchmark_ids for slot in self.slots
        ):
            raise CalibrationError("manifest references foreign benchmark cases")
        expected = {
            (case_id, judge, order, trial)
            for case_id in selected
            for judge, trial in judges
            for order in PresentationOrder
        }
        if not expected <= {
            (slot.case_id, slot.judge_id, slot.order, slot.trial_id) for slot in self.slots
        }:
            raise CalibrationError(
                "manifest must declare all selected benchmark cases and both orders"
            )
        by_unit: dict[tuple[str, str, str], list[ExpectedSlot]] = {}
        for slot in self.slots:
            by_unit.setdefault((slot.case_id, slot.judge_id, slot.trial_id), []).append(slot)
        for pair in by_unit.values():
            if (
                len(pair) != 2
                or len({slot.eligible for slot in pair}) != 1
                or len({slot.identity for slot in pair}) != 1
            ):
                raise CalibrationError(
                    "manifest unit has conflicting eligibility or judge identity"
                )

    def document(self) -> dict[str, Any]:
        return {
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "slots": [slot.document() for slot in self.slots],
            "metadata": json_value(self.metadata),
        }


def parse_evidence_manifest(document: Mapping[str, Any]) -> EvidenceManifest:
    raw = expect_mapping(document, "manifest", error_cls=CalibrationError)
    slots: list[ExpectedSlot] = []
    for item in expect_sequence(raw.get("slots"), "manifest.slots", error_cls=CalibrationError):
        slot = expect_mapping(item, "slot", error_cls=CalibrationError)
        identity = expect_mapping(slot.get("identity"), "slot.identity", error_cls=CalibrationError)
        try:
            order = PresentationOrder(slot.get("order"))
        except (ValueError, TypeError) as exc:
            raise CalibrationError("invalid slot order") from exc
        slots.append(
            ExpectedSlot(
                required_string(slot.get("case_id"), "slot.case_id", error_cls=CalibrationError),
                required_string(slot.get("judge_id"), "slot.judge_id", error_cls=CalibrationError),
                ModelIdentity(
                    required_string(
                        identity.get("provider"), "slot.provider", error_cls=CalibrationError
                    ),
                    required_string(
                        identity.get("model"), "slot.model", error_cls=CalibrationError
                    ),
                ),
                order,
                slot.get("status", "missing"),
                slot.get("reason", ""),
                _extras(
                    slot,
                    {
                        "case_id",
                        "judge_id",
                        "identity",
                        "order",
                        "status",
                        "reason",
                        "metadata",
                        "trial_id",
                    },
                ),
                trial_id=slot.get("trial_id", "default"),
            )
        )
    return EvidenceManifest(
        required_string(
            raw.get("benchmark_fingerprint"),
            "manifest.benchmark_fingerprint",
            error_cls=CalibrationError,
        ),
        tuple(slots),
        _extras(raw, {"benchmark_fingerprint", "slots", "metadata"}),
    )


def _extras(raw: Mapping[str, Any], known: set[str]) -> Mapping[str, Any]:
    declared = expect_mapping(raw.get("metadata", {}), "metadata", error_cls=CalibrationError)
    return {**{key: value for key, value in raw.items() if key not in known}, **declared}


def manifest_from_slots(
    benchmark: Benchmark, documents: Sequence[Mapping[str, Any]]
) -> EvidenceManifest:
    slots: list[ExpectedSlot] = []
    for document in documents:
        receipts = document.get("candidate_receipts")
        cases = [
            case
            for case in benchmark.cases
            if case.input_hash == document.get("task_receipt")
            and {receipt.id: receipt.content_hash for receipt in case.candidates} == receipts
        ]
        if len(cases) != 1:
            raise CalibrationError("expected slot has no unique benchmark task/content binding")
        slot = dict(document)
        slot["case_id"] = cases[0].id
        slots.append(
            parse_evidence_manifest(
                {"benchmark_fingerprint": benchmark.fingerprint, "slots": [slot]}
            ).slots[0]
        )
    manifest = EvidenceManifest(benchmark.fingerprint, tuple(slots))
    manifest.validate(benchmark, tuple(slot.case_id for slot in slots))
    return manifest
