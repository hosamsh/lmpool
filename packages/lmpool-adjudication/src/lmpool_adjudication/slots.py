
from __future__ import annotations

from typing import Any

from lmpool.errors import ConfigurationError

from .evidence import content_fingerprint
from .models import BallotTarget

JUDGING_RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["ballots", "expected_slots"],
    "properties": {"ballots": {"type": "array"}, "expected_slots": {"type": "array"}},
    "additionalProperties": True,
}


def expected_slot_document(target: BallotTarget, *, status: str = "missing") -> dict[str, Any]:
    if status not in {"missing", "recorded", "failed", "excluded"}:
        raise ConfigurationError("invalid expected ballot status")
    return {
        "ballot_id": target.id,
        "task_receipt": target.task_receipt,
        "guidance_receipts": list(target.guidance_receipts),
        "rubric_receipt": target.rubric_receipt,
        "dimension": "overall",
        "candidate_receipts": {
            candidate.id: content_fingerprint(candidate.content)
            for candidate in (target.candidate_a, target.candidate_b)
        },
        "judge_id": target.judge.id,
        "identity": {
            "provider": target.judge.identity.provider,
            "model": target.judge.identity.model,
        },
        "order": target.order.value,
        "status": "recused" if target.recusal_reason is not None else status,
        "reason": target.recusal_reason or "",
        "panel_identity": None
        if target.panel_identity is None
        else target.panel_identity.document(),
    }
