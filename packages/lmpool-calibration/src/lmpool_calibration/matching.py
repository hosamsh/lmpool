
from __future__ import annotations

from lmpool_adjudication import BallotEvidence, Verdict

from .cases import BenchmarkCase
from .errors import CalibrationError
from .schema import PairwiseLabel, ReferenceKind


def verify_candidate_content(case: BenchmarkCase, evidence: BallotEvidence) -> None:
    if case.schema.kind is not ReferenceKind.PAIRWISE:
        raise CalibrationError("candidate verification applies to pairwise cases")
    if (
        evidence.raw.get("schema_kind", "pairwise") != "pairwise"
        or evidence.raw.get("dimension", "overall") != case.schema.dimension
    ):
        raise CalibrationError("ballot label schema does not match the benchmark case")
    if (
        case.schema.rubric_fingerprint is not None
        and evidence.raw.get("rubric_receipt") != case.schema.rubric_fingerprint
    ):
        raise CalibrationError("ballot rubric receipt does not match the benchmark schema")
    expected = set(case.candidate_order())
    if {evidence.candidate_a, evidence.candidate_b} != expected:
        raise CalibrationError(
            f"ballot candidates do not match case {case.id!r} canonical candidates"
        )
    for receipt in case.candidates:
        got = evidence.candidate_receipts.get(receipt.id)
        if got is None:
            raise CalibrationError(
                f"ballot carries no content receipt for candidate {receipt.id!r}"
            )
        if got != receipt.content_hash:
            raise CalibrationError(
                f"candidate {receipt.id!r} content hash does not match the benchmark case"
            )
    if evidence.task_receipt is None:
        raise CalibrationError("ballot carries no task receipt")
    if evidence.task_receipt != case.input_hash:
        raise CalibrationError("ballot task receipt does not match the benchmark case input")


def canonical_preference(case: BenchmarkCase, evidence: BallotEvidence) -> PairwiseLabel | None:
    verify_candidate_content(case, evidence)
    if evidence.verdict is Verdict.TIE:
        return PairwiseLabel.TIE
    winner = evidence.winner
    if winner is None:
        return None
    first, second = case.candidate_order()
    if winner == first:
        return PairwiseLabel.CANDIDATE_A
    if winner == second:
        return PairwiseLabel.CANDIDATE_B
    raise CalibrationError("ballot winner is not a benchmark case candidate")


__all__ = ["canonical_preference", "verify_candidate_content"]
