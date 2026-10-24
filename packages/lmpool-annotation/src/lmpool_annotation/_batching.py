
from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

from lmpool.errors import ConfigurationError
from lmpool.planning.estimator import TokenEstimator
from lmpool.validation import mutable_json

from lmpool_annotation._records import (
    AnnotationBatch,
    AnnotationRecord,
)


class BatchingError(ConfigurationError):
    pass


@dataclass(frozen=True, slots=True)
class BatchPlanner:
    batch_input_tokens: int = 9_000
    hard_record_tokens: int | None = None
    max_records: int | None = None
    oversized_record: str = "error"
    content_fields: tuple[str, ...] = ()
    estimator: TokenEstimator = field(kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.batch_input_tokens, int) or isinstance(
            self.batch_input_tokens, bool
        ):
            raise BatchingError("batch_input_tokens must be an integer")
        if self.batch_input_tokens <= 0:
            raise BatchingError("batch_input_tokens must be positive")
        if self.hard_record_tokens is not None:
            if not isinstance(self.hard_record_tokens, int) or isinstance(
                self.hard_record_tokens, bool
            ):
                raise BatchingError("hard_record_tokens must be an integer")
            if self.hard_record_tokens <= 0:
                raise BatchingError("hard_record_tokens must be positive")
        if self.max_records is not None and self.max_records < 1:
            raise BatchingError("max_records must be positive")
        if self.oversized_record not in {"error", "truncate"}:
            raise BatchingError("oversized_record must be error or truncate")
        if not isinstance(self.estimator, TokenEstimator):
            raise BatchingError("estimator must implement TokenEstimator")

    def plan(self, records: Sequence[AnnotationRecord]) -> tuple[AnnotationBatch, ...]:
        grouped = self._group_records(records)
        batches: list[AnnotationBatch] = []
        for partition_id in sorted(grouped, key=_partition_sort_key):
            partition_records = sorted(grouped[partition_id], key=_record_sort_key)
            batches.extend(
                self._plan_partition(partition_id=partition_id, records=partition_records)
            )
        return tuple(
            replace(batch, id=f"batch-{index:06d}", batch_index=index)
            for index, batch in enumerate(batches)
        )

    def _group_records(
        self,
        records: Sequence[AnnotationRecord],
    ) -> Mapping[str | None, list[AnnotationRecord]]:
        grouped: defaultdict[str | None, list[AnnotationRecord]] = defaultdict(list)
        for record in records:
            grouped[record.partition_id].append(record)
        return grouped

    def _plan_partition(
        self,
        *,
        partition_id: str | None,
        records: Sequence[AnnotationRecord],
    ) -> tuple[AnnotationBatch, ...]:
        batches: list[AnnotationBatch] = []
        current_records: list[AnnotationRecord] = []
        current_tokens = 0

        def flush() -> None:
            nonlocal current_records, current_tokens
            if not current_records:
                return
            batches.append(
                AnnotationBatch(
                    id=_batch_id(partition_id, len(batches)),
                    partition_id=partition_id,
                    batch_index=len(batches),
                    records=tuple(current_records),
                    estimated_tokens=current_tokens,
                    metadata={"record_count": len(current_records)},
                )
            )
            current_records = []
            current_tokens = 0

        for record in records:
            prepared_record = self._prepare_record(record)
            candidate = (*current_records, prepared_record)
            candidate_tokens = self._estimate_batch(candidate)
            if current_records and (
                candidate_tokens > self.batch_input_tokens
                or (self.max_records is not None and len(current_records) >= self.max_records)
            ):
                flush()
                candidate = (prepared_record,)
                candidate_tokens = self._estimate_batch(candidate)
            current_records.append(prepared_record)
            current_tokens = candidate_tokens
        flush()
        return tuple(batches)

    def _prepare_record(self, record: AnnotationRecord) -> AnnotationRecord:
        record_tokens = self._estimate_batch((record,))
        if self.hard_record_tokens is None or record_tokens <= self.hard_record_tokens:
            return record
        if self.oversized_record == "truncate":
            return self._truncate(record, self.hard_record_tokens)
        raise BatchingError(
            f"record {record.id!r} is estimated at {record_tokens} tokens, "
            f"above hard_record_tokens={self.hard_record_tokens}"
        )

    def _estimate_batch(self, records: Sequence[AnnotationRecord]) -> int:
        return self.estimator.count_text(
            _compact_json({"records": [record.to_prompt_dict() for record in records]})
        )

    def _truncate(self, record: AnnotationRecord, token_limit: int) -> AnnotationRecord:
        fields: dict[str, Any] = dict(record.fields)
        candidates = self.content_fields or tuple(
            key for key, value in fields.items() if isinstance(value, str)
        )
        missing = [name for name in candidates if not isinstance(fields.get(name), str)]
        if missing:
            raise BatchingError(
                f"record {record.id!r} cannot truncate non-string fields: " + ", ".join(missing)
            )
        while (
            self.estimator.count_text(_compact_json({"records": [{"id": record.id, **fields}]}))
            > token_limit
        ):
            field_name = max(
                candidates,
                key=lambda name: len(cast(str, fields[name])),
                default=None,
            )
            if field_name is None or not fields[field_name]:
                raise BatchingError(
                    f"record {record.id!r} metadata alone exceeds failover-safe capacity"
                )
            text = cast(str, fields[field_name])
            fields[field_name] = text[: max(0, len(text) // 2)]
        return record.with_fields(
            fields,
            metadata={**record.metadata, "truncated": candidates},
        )


def _partition_sort_key(value: str | None) -> tuple[int, str]:
    return (0, "") if value is None else (1, value)


def _record_sort_key(record: AnnotationRecord) -> tuple[tuple[tuple[int, Any], ...], str]:
    return (tuple(_stable_sort_value(value) for value in record.order_key), record.id)


def _stable_sort_value(value: object) -> tuple[int, Any]:
    if value is None:
        return (0, "")
    if isinstance(value, bool):
        return (1, value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise BatchingError("record order values must be finite")
        return (2, value)
    if isinstance(value, str):
        return (3, value)
    return (4, _compact_json(value))


def _batch_id(partition_id: str | None, batch_index: int) -> str:
    if partition_id is None:
        return f"batch-{batch_index:04d}"
    return f"{partition_id}:batch-{batch_index:04d}"


def _compact_json(value: object) -> str:
    return json.dumps(mutable_json(value), sort_keys=True, separators=(",", ":"))
