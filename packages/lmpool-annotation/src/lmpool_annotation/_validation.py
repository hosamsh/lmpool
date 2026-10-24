
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from lmpool.errors import LMPoolError
from lmpool.validation import field as _field
from lmpool.validation import freeze_value as _freeze_value_impl
from lmpool.validation import validate_mapping_keys

from lmpool_annotation._records import AnnotationBatch
from lmpool_annotation._tasks import AnnotationTask


class AnnotationValidationError(LMPoolError):
    pass


@dataclass(frozen=True, slots=True)
class AnnotationRecordResult:
    id: str
    annotations: Mapping[str, Any]
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise AnnotationValidationError("record result id must be a non-empty string")
        if not isinstance(self.annotations, Mapping):
            raise AnnotationValidationError("record result annotations must be a mapping")
        _validate_mapping_keys(self.annotations, "annotations")
        _validate_mapping_keys(self.extra, "extra")
        object.__setattr__(self, "annotations", _freeze_value(self.annotations))
        object.__setattr__(self, "extra", _freeze_value(self.extra))


@dataclass(frozen=True, slots=True)
class AnnotationBatchResult:
    batch_id: str
    partition_id: str | None
    records: tuple[AnnotationRecordResult, ...]
    raw: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.batch_id, str) or not self.batch_id:
            raise AnnotationValidationError("batch_id must be a non-empty string")
        if self.partition_id is not None and not isinstance(self.partition_id, str):
            raise AnnotationValidationError("partition_id must be a string or None")
        for record in self.records:
            if not isinstance(record, AnnotationRecordResult):
                raise AnnotationValidationError(
                    "records must contain only AnnotationRecordResult instances"
                )
        _validate_mapping_keys(self.raw, "raw")
        object.__setattr__(self, "raw", _freeze_value(self.raw))


@dataclass(frozen=True, slots=True)
class OutputValidator:
    allow_extra_annotations: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.allow_extra_annotations, bool):
            raise AnnotationValidationError("allow_extra_annotations must be a boolean")

    def validate(
        self,
        *,
        batch: AnnotationBatch,
        tasks: Sequence[AnnotationTask],
        response: object,
    ) -> AnnotationBatchResult:
        normalized_tasks = _normalize_tasks(tasks)
        payload = _payload_from_response(response)
        records = _records_from_payload(payload)
        expected_ids = batch.record_ids
        results_by_id: dict[str, AnnotationRecordResult] = {}
        for index, item in enumerate(records):
            record = _record_result_from_mapping(item, f"records[{index}]")
            if record.id not in expected_ids:
                raise AnnotationValidationError(f"unknown annotation record id: {record.id!r}")
            if record.id in results_by_id:
                raise AnnotationValidationError(f"duplicate annotation record id: {record.id!r}")
            self._validate_annotations(record, normalized_tasks)
            results_by_id[record.id] = record

        missing = tuple(record_id for record_id in expected_ids if record_id not in results_by_id)
        if missing:
            raise AnnotationValidationError(f"missing annotation record ids: {missing!r}")

        return AnnotationBatchResult(
            batch_id=batch.id,
            partition_id=batch.partition_id,
            records=tuple(results_by_id[record_id] for record_id in expected_ids),
            raw=payload,
        )

    def _validate_annotations(
        self,
        record: AnnotationRecordResult,
        tasks: Sequence[AnnotationTask],
    ) -> None:
        expected_fields = tuple(task.output_field for task in tasks)
        for field_name in expected_fields:
            if field_name not in record.annotations:
                raise AnnotationValidationError(
                    f"record {record.id!r} is missing annotation field {field_name!r}"
                )
        if not self.allow_extra_annotations:
            for field_name in record.annotations:
                if field_name not in expected_fields:
                    raise AnnotationValidationError(
                        f"record {record.id!r} has unknown annotation field {field_name!r}"
                    )
        for task in tasks:
            value = record.annotations[task.output_field]
            _validate_task_value(record.id, task, value)


def _payload_from_response(response: object) -> Mapping[str, Any]:
    metadata = _field(response, "metadata")
    structured = _mapping_field(metadata, "structured")
    parsed = _field(structured, "parsed")
    if parsed is not None:
        if not isinstance(parsed, Mapping):
            raise AnnotationValidationError("structured parsed output must be a mapping")
        return cast(Mapping[str, Any], parsed)

    content = _field(response, "content")
    if not isinstance(content, str) or not content:
        raise AnnotationValidationError("response content must contain annotation JSON")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise AnnotationValidationError(
            f"annotation response JSON parse failed at line {exc.lineno}, "
            f"column {exc.colno}: {exc.msg}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise AnnotationValidationError("annotation response must be a JSON object")
    return cast(Mapping[str, Any], payload)


def _records_from_payload(payload: Mapping[str, Any]) -> Sequence[object]:
    records = payload.get("records")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
        raise AnnotationValidationError("annotation response must contain records array")
    return records


def _record_result_from_mapping(value: object, path: str) -> AnnotationRecordResult:
    if not isinstance(value, Mapping):
        raise AnnotationValidationError(f"{path} must be a mapping")
    mapping = cast(Mapping[str, Any], value)
    record_id = mapping.get("id")
    if not isinstance(record_id, str) or not record_id:
        raise AnnotationValidationError(f"{path}.id must be a non-empty string")
    annotations = mapping.get("annotations")
    if not isinstance(annotations, Mapping):
        raise AnnotationValidationError(f"{path}.annotations must be a mapping")
    extra = {key: item for key, item in mapping.items() if key not in {"id", "annotations"}}
    return AnnotationRecordResult(
        id=record_id,
        annotations=cast(Mapping[str, Any], annotations),
        extra=extra,
    )


def _normalize_tasks(tasks: Sequence[AnnotationTask]) -> tuple[AnnotationTask, ...]:
    if not isinstance(tasks, Sequence):
        raise AnnotationValidationError("tasks must be a sequence")
    normalized = tuple(tasks)
    if not normalized:
        raise AnnotationValidationError("tasks must not be empty")
    seen_fields: set[str] = set()
    for task in normalized:
        if not isinstance(task, AnnotationTask):
            raise AnnotationValidationError("tasks must contain only AnnotationTask instances")
        if task.output_field in seen_fields:
            raise AnnotationValidationError(
                f"tasks must have unique output_field values: {task.output_field!r}"
            )
        seen_fields.add(task.output_field)
    return normalized


def _validate_task_value(record_id: str, task: AnnotationTask, value: object) -> None:
    if value is None:
        if task.nullable:
            return
        raise AnnotationValidationError(
            f"record {record_id!r} field {task.output_field!r} must not be null"
        )
    if task.output_type == "string":
        if not isinstance(value, str):
            raise AnnotationValidationError(
                f"record {record_id!r} field {task.output_field!r} must be a string"
            )
        _validate_vocabulary(record_id, task, value)
        return
    if task.output_type == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            raise AnnotationValidationError(
                f"record {record_id!r} field {task.output_field!r} must be an integer"
            )
        return
    if task.output_type == "float":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise AnnotationValidationError(
                f"record {record_id!r} field {task.output_field!r} must be a number"
            )
        return
    if task.output_type == "boolean":
        if not isinstance(value, bool):
            raise AnnotationValidationError(
                f"record {record_id!r} field {task.output_field!r} must be a boolean"
            )
        return
    if task.output_type == "array_of_strings":
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
            raise AnnotationValidationError(
                f"record {record_id!r} field {task.output_field!r} must be an array"
            )
        for item in value:
            if not isinstance(item, str):
                raise AnnotationValidationError(
                    f"record {record_id!r} field {task.output_field!r} must contain only strings"
                )
            _validate_vocabulary(record_id, task, item)
        return
    if not isinstance(value, Mapping):
        raise AnnotationValidationError(
            f"record {record_id!r} field {task.output_field!r} must be an object"
        )


def _validate_vocabulary(record_id: str, task: AnnotationTask, value: str) -> None:
    if not task.vocabulary:
        return
    allowed = tuple(item.value for item in task.vocabulary)
    if value not in allowed:
        raise AnnotationValidationError(
            f"record {record_id!r} field {task.output_field!r} must be one of {allowed!r}"
        )


def _mapping_field(value: object | None, name: str) -> Mapping[str, Any] | None:
    field = _field(value, name)
    if field is None:
        return None
    if not isinstance(field, Mapping):
        raise AnnotationValidationError(f"{name} must be a mapping")
    return cast(Mapping[str, Any], field)


def _freeze_value(value: object) -> object:
    return _freeze_value_impl(value)


def _validate_mapping_keys(value: object, path: str) -> None:
    validate_mapping_keys(value, path, error_cls=AnnotationValidationError)
