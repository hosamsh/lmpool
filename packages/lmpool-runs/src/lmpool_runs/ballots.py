
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from lmpool.errors import ConfigurationError

BALLOT_RECORDED = "recorded"
BALLOT_RECUSED = "recused"

BALLOT_ORDER_SINGLE = "single"
BALLOT_ORDER_AB = "ab"
BALLOT_ORDER_BA = "ba"

_VALID_STATUSES = frozenset({BALLOT_RECORDED, BALLOT_RECUSED})
_VALID_ORDERS = frozenset({BALLOT_ORDER_SINGLE, BALLOT_ORDER_AB, BALLOT_ORDER_BA})


def _require_non_empty(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigurationError(f"ballot {name} must be a non-empty string")
    return value


@dataclass(frozen=True, slots=True)
class BallotRecord:
    ballot_id: str
    part_id: str
    judge_id: str
    match_id: str | None = None
    candidate_a: str | None = None
    candidate_b: str | None = None
    presentation_order: str = BALLOT_ORDER_SINGLE
    origin_model: str | None = None
    status: str = BALLOT_RECORDED
    label: str | None = None
    score: str | None = None
    recusal_reason: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("ballot_id", "part_id", "judge_id"):
            _require_non_empty(getattr(self, name), name)
        if self.presentation_order not in _VALID_ORDERS:
            raise ConfigurationError(
                f"ballot presentation_order must be one of: {', '.join(sorted(_VALID_ORDERS))}"
            )
        if self.status not in _VALID_STATUSES:
            raise ConfigurationError(
                f"ballot status must be one of: {', '.join(sorted(_VALID_STATUSES))}"
            )
        if self.presentation_order == BALLOT_ORDER_SINGLE:
            if self.candidate_b is not None:
                raise ConfigurationError("single-order ballots must not declare candidate_b")
        else:
            _require_non_empty(self.candidate_a, "candidate_a")
            _require_non_empty(self.candidate_b, "candidate_b")
            _require_non_empty(self.match_id, "match_id")
        if self.status == BALLOT_RECUSED:
            _require_non_empty(self.recusal_reason, "recusal_reason")
            if self.label is not None:
                raise ConfigurationError("recused ballots must not carry a label")
        else:
            if self.label is None:
                raise ConfigurationError("recorded ballots must carry a label")
            if not isinstance(self.label, str):
                raise ConfigurationError("ballot label must be a string")
            if self.recusal_reason is not None:
                raise ConfigurationError("recorded ballots must not carry a recusal_reason")
        if self.score is not None:
            try:
                Decimal(self.score)
            except InvalidOperation as exc:
                raise ConfigurationError("ballot score must be a decimal-parseable string") from exc
        if not isinstance(self.payload, Mapping):
            raise ConfigurationError("ballot payload must be a mapping")


def extract_ballots(
    compiled: object,
    part_id: str,
    output: str,
    model_names: tuple[str, ...],
) -> tuple[BallotRecord, ...]:
    extractor = getattr(compiled, "ballot_extractor", None)
    if extractor is None:
        return ()
    records = extractor(part_id, output, tuple(model_names))
    if isinstance(records, BallotRecord):
        records = (records,)
    validated: list[BallotRecord] = []
    for record in records:
        if not isinstance(record, BallotRecord):
            raise ConfigurationError(
                f"ballot extractor must return BallotRecord values; got {type(record).__name__}"
            )
        if record.part_id != part_id:
            raise ConfigurationError(
                f"ballot {record.ballot_id!r} declares part {record.part_id!r} "
                f"but was extracted from part {part_id!r}"
            )
        validated.append(record)
    return tuple(validated)


__all__ = [
    "BALLOT_ORDER_AB",
    "BALLOT_ORDER_BA",
    "BALLOT_ORDER_SINGLE",
    "BALLOT_RECORDED",
    "BALLOT_RECUSED",
    "BallotRecord",
    "extract_ballots",
]
