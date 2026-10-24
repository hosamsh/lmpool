
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, cast

from lmpool.errors import ConfigurationError
from lmpool.validation import expect_mapping as _expect_mapping_impl
from lmpool.validation import freeze_mapping as _freeze_mapping_impl
from lmpool.validation import mutable_json as _mutable_json
from lmpool.validation import optional_mapping as _optional_mapping_impl
from lmpool.validation import optional_string as _optional_string_impl
from lmpool.validation import require_non_empty_string as _validate_non_empty_string_impl
from lmpool.validation import required_string as _required_string_impl

_RECORD_RESERVED_FIELDS: frozenset[str] = frozenset(
    {"id", "fields", "partition_id", "order_key", "metadata"}
)


class AnnotationRecordConfigError(ConfigurationError):
    pass


@dataclass(frozen=True, slots=True)
class AnnotationRecord:
    id: str
    fields: Mapping[str, Any]
    partition_id: str | None = None
    order_key: Sequence[Any] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty_string(self.id, "id")
        fields = _freeze_mapping(self.fields, "fields")
        if "id" in fields:
            raise AnnotationRecordConfigError("fields must not contain reserved key 'id'")
        if self.partition_id is not None:
            _validate_non_empty_string(self.partition_id, "partition_id")
        order_key = _normalize_order_key(self.order_key, "order_key")
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "order_key", order_key)
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata, "metadata"))
        object.__setattr__(self, "extra", _freeze_mapping(self.extra, "extra"))

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        id_field: str = "id",
        partition_field: str = "partition_id",
        order_fields: Sequence[str] = (),
        path: str = "record",
    ) -> AnnotationRecord:
        data = _expect_mapping(value, path)
        record_id = _required_string(data.get(id_field), f"{path}.{id_field}")
        partition_id = _optional_string(data.get(partition_field), f"{path}.{partition_field}")
        metadata = _optional_mapping(data.get("metadata"), f"{path}.metadata")
        order_key_value = data.get("order_key")
        if order_key_value is None and order_fields:
            order_key = tuple(data.get(field_name) for field_name in order_fields)
        else:
            order_key = _normalize_order_key(order_key_value or (), f"{path}.order_key")

        if "fields" in data:
            fields = _expect_mapping(data.get("fields"), f"{path}.fields")
            extra = {
                key: item
                for key, item in data.items()
                if key not in _RECORD_RESERVED_FIELDS
                and key not in {id_field, partition_field}
                and key not in set(order_fields)
            }
        else:
            reserved = {
                id_field,
                partition_field,
                "order_key",
                "metadata",
                *order_fields,
            }
            fields = {key: item for key, item in data.items() if key not in reserved}
            extra = {}

        return cls(
            id=record_id,
            fields=fields,
            partition_id=partition_id,
            order_key=order_key,
            metadata=metadata,
            extra=extra,
        )

    def to_prompt_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": self.id}
        payload.update(cast(dict[str, Any], _mutable_json(self.fields)))
        return payload

    def with_fields(
        self,
        fields: Mapping[str, Any],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> AnnotationRecord:
        return AnnotationRecord(
            id=self.id,
            fields=fields,
            partition_id=self.partition_id,
            order_key=self.order_key,
            metadata=self.metadata if metadata is None else metadata,
            extra=self.extra,
        )


@dataclass(frozen=True, slots=True)
class AnnotationBatch:
    id: str
    partition_id: str | None
    batch_index: int
    records: Sequence[AnnotationRecord]
    estimated_tokens: int
    metadata: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty_string(self.id, "id")
        if self.partition_id is not None:
            _validate_non_empty_string(self.partition_id, "partition_id")
        if not isinstance(self.batch_index, int) or isinstance(self.batch_index, bool):
            raise AnnotationRecordConfigError("batch_index must be an integer")
        if self.batch_index < 0:
            raise AnnotationRecordConfigError("batch_index must be non-negative")
        records = tuple(self.records)
        if not records:
            raise AnnotationRecordConfigError("records must not be empty")
        seen_ids: set[str] = set()
        for record in records:
            if not isinstance(record, AnnotationRecord):
                raise AnnotationRecordConfigError(
                    "records must contain only AnnotationRecord instances"
                )
            if record.id in seen_ids:
                raise AnnotationRecordConfigError(
                    f"records must have unique ids inside a batch: {record.id!r}"
                )
            seen_ids.add(record.id)
            if record.partition_id != self.partition_id:
                raise AnnotationRecordConfigError(
                    f"record {record.id!r} partition does not match batch partition"
                )
        if not isinstance(self.estimated_tokens, int) or isinstance(self.estimated_tokens, bool):
            raise AnnotationRecordConfigError("estimated_tokens must be an integer")
        if self.estimated_tokens < 0:
            raise AnnotationRecordConfigError("estimated_tokens must be non-negative")
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata, "metadata"))
        object.__setattr__(self, "extra", _freeze_mapping(self.extra, "extra"))

    @property
    def record_ids(self) -> tuple[str, ...]:
        return tuple(record.id for record in self.records)

    def annotation_metadata(self, *, task_fields: Sequence[str] = ()) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "kind": "annotation_batch",
            "batch_id": self.id,
            "partition_id": self.partition_id,
            "batch_index": self.batch_index,
            "record_ids": self.record_ids,
            "estimated_tokens": self.estimated_tokens,
        }
        if task_fields:
            metadata["task_fields"] = tuple(task_fields)
        if self.metadata:
            metadata["batch_metadata"] = _mutable_json(self.metadata)
        return metadata


def normalize_records(
    records: Sequence[AnnotationRecord | Mapping[str, Any]],
    *,
    id_field: str = "id",
    partition_field: str = "partition_id",
    order_fields: Sequence[str] = (),
) -> tuple[AnnotationRecord, ...]:
    normalized: list[AnnotationRecord] = []
    for index, record in enumerate(records):
        if isinstance(record, AnnotationRecord):
            normalized.append(record)
            continue
        if isinstance(record, Mapping):
            normalized.append(
                AnnotationRecord.from_mapping(
                    cast(Mapping[str, Any], record),
                    id_field=id_field,
                    partition_field=partition_field,
                    order_fields=order_fields,
                    path=f"records[{index}]",
                )
            )
            continue
        raise AnnotationRecordConfigError(
            "records must contain AnnotationRecord instances or mappings"
        )
    return tuple(normalized)


def _expect_mapping(value: object, path: str) -> Mapping[str, Any]:
    return _expect_mapping_impl(value, path, error_cls=AnnotationRecordConfigError)


def _optional_mapping(value: object, path: str) -> Mapping[str, Any]:
    return _optional_mapping_impl(value, path, error_cls=AnnotationRecordConfigError)


def _required_string(value: object, path: str) -> str:
    return _required_string_impl(value, path, error_cls=AnnotationRecordConfigError)


def _optional_string(value: object, path: str) -> str | None:
    return _optional_string_impl(value, path, error_cls=AnnotationRecordConfigError)


def _validate_non_empty_string(value: object, path: str) -> None:
    _validate_non_empty_string_impl(value, path, error_cls=AnnotationRecordConfigError)


def _normalize_order_key(value: object, path: str) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, Sequence):
        return (value,)
    return tuple(value)


def _freeze_mapping(value: Mapping[str, Any], path: str) -> Mapping[str, Any]:
    return _freeze_mapping_impl(
        value,
        path,
        error_cls=AnnotationRecordConfigError,
        transform_leaf=_freeze_leaf,
    )


def _freeze_leaf(value: object) -> object:
    if isinstance(value, Decimal):
        return str(value)
    return value
