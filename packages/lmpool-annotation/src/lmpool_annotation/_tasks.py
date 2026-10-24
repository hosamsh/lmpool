
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

from lmpool.documents import DocumentReadBudget, load_document
from lmpool.errors import ConfigurationError
from lmpool.validation import expect_mapping as _expect_mapping_impl
from lmpool.validation import expect_sequence as _expect_sequence_impl
from lmpool.validation import freeze_mapping as _freeze_mapping_impl
from lmpool.validation import freeze_value as _freeze_value_impl
from lmpool.validation import mutable_json as _mutable_json
from lmpool.validation import optional_mapping as _optional_mapping_impl
from lmpool.validation import optional_string as _optional_string_impl
from lmpool.validation import require_non_empty_string as _validate_non_empty_string_impl
from lmpool.validation import required_string as _required_string_impl
from lmpool.validation import validate_mapping_keys

from lmpool_annotation._task_loading import (
    DEFAULT_TASK_LOAD_LIMITS,
    TaskExpansionBudget,
    TaskLoadLimits,
    check_task_limit,
    task_files,
)

TaskOutputType = Literal[
    "string",
    "integer",
    "float",
    "boolean",
    "array_of_strings",
    "object",
]

_OUTPUT_TYPES: frozenset[str] = frozenset(
    {"string", "integer", "float", "boolean", "array_of_strings", "object"}
)
_TASK_FIELDS: frozenset[str] = frozenset(
    {
        "name",
        "output_field",
        "output_type",
        "description",
        "applies_to",
        "vocabulary",
        "rules",
        "nullable",
        "presentation",
        "metadata",
    }
)
_VOCABULARY_FIELDS: frozenset[str] = frozenset({"value", "label", "description", "metadata"})
_DEFAULT_INCLUDE: tuple[str, ...] = ("*.yaml", "*.yml")


class AnnotationTaskConfigError(ConfigurationError):
    pass


@dataclass(frozen=True, slots=True)
class VocabularyItem:
    value: str
    label: str | None = None
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty_string(self.value, "vocabulary.value")
        if self.label is not None:
            _validate_non_empty_string(self.label, "vocabulary.label")
        if not isinstance(self.description, str):
            raise AnnotationTaskConfigError("vocabulary.description must be a string")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata, "metadata"))
        object.__setattr__(self, "extra", _freeze_mapping(self.extra, "extra"))

    @classmethod
    def from_value(cls, value: object, *, path: str) -> VocabularyItem:
        if isinstance(value, str):
            return cls(value=value)
        data = _expect_mapping(value, path)
        extra = {key: item for key, item in data.items() if key not in _VOCABULARY_FIELDS}
        return cls(
            value=_required_string(data.get("value"), f"{path}.value"),
            label=_optional_string(data.get("label"), f"{path}.label"),
            description=_optional_string(data.get("description"), f"{path}.description") or "",
            metadata=_optional_mapping(data.get("metadata"), f"{path}.metadata"),
            extra=extra,
        )

    def to_prompt_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"value": self.value}
        if self.label is not None:
            payload["label"] = self.label
        if self.description:
            payload["description"] = self.description
        return payload


@dataclass(frozen=True, slots=True)
class AnnotationTask:
    name: str
    output_field: str
    output_type: TaskOutputType
    description: str = ""
    applies_to: str | None = None
    vocabulary: Sequence[VocabularyItem] = field(default_factory=tuple)
    rules: Sequence[str] = field(default_factory=tuple)
    nullable: bool = False
    presentation: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty_string(self.name, "name")
        _validate_non_empty_string(self.output_field, "output_field")
        if self.output_type not in _OUTPUT_TYPES:
            raise AnnotationTaskConfigError(
                "output_type must be one of: " + ", ".join(sorted(_OUTPUT_TYPES))
            )
        if not isinstance(self.description, str):
            raise AnnotationTaskConfigError("description must be a string")
        if self.applies_to is not None:
            _validate_non_empty_string(self.applies_to, "applies_to")
        if not isinstance(self.nullable, bool):
            raise AnnotationTaskConfigError("nullable must be a boolean")
        vocabulary = tuple(self.vocabulary)
        for item in vocabulary:
            if not isinstance(item, VocabularyItem):
                raise AnnotationTaskConfigError(
                    "vocabulary must contain only VocabularyItem instances"
                )
        rules = tuple(self.rules)
        for rule in rules:
            _validate_non_empty_string(rule, "rules item")
        object.__setattr__(self, "vocabulary", vocabulary)
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "presentation", _freeze_mapping(self.presentation, "presentation"))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata, "metadata"))
        object.__setattr__(self, "extra", _freeze_mapping(self.extra, "extra"))

    @classmethod
    def from_mapping(cls, value: object, *, path: str = "task") -> AnnotationTask:
        data = _expect_mapping(value, path)
        extra = {key: item for key, item in data.items() if key not in _TASK_FIELDS}
        return cls(
            name=_required_string(data.get("name"), f"{path}.name"),
            output_field=_required_string(data.get("output_field"), f"{path}.output_field"),
            output_type=_parse_output_type(data.get("output_type"), f"{path}.output_type"),
            description=_optional_string(data.get("description"), f"{path}.description") or "",
            applies_to=_optional_string(data.get("applies_to"), f"{path}.applies_to"),
            vocabulary=_parse_vocabulary(data.get("vocabulary"), f"{path}.vocabulary"),
            rules=_parse_rules(data.get("rules"), f"{path}.rules"),
            nullable=_parse_bool(data.get("nullable", False), f"{path}.nullable"),
            presentation=_optional_mapping(data.get("presentation"), f"{path}.presentation"),
            metadata=_optional_mapping(data.get("metadata"), f"{path}.metadata"),
            extra=extra,
        )

    def to_prompt_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "output_field": self.output_field,
            "output_type": self.output_type,
        }
        if self.description:
            payload["description"] = self.description
        if self.applies_to is not None:
            payload["applies_to"] = self.applies_to
        if self.vocabulary:
            payload["vocabulary"] = [item.to_prompt_dict() for item in self.vocabulary]
        if self.rules:
            payload["rules"] = list(self.rules)
        return payload

    def to_config_dict(self) -> dict[str, Any]:
        payload = self.to_prompt_dict()
        payload["nullable"] = self.nullable
        if self.presentation:
            payload["presentation"] = _mutable_json(self.presentation)
        if self.metadata:
            payload["metadata"] = _mutable_json(self.metadata)
        payload.update(cast(dict[str, Any], _mutable_json(self.extra)))
        return payload


def load_tasks(
    path: str | Path,
    *,
    include: str | Sequence[str] = _DEFAULT_INCLUDE,
    limits: TaskLoadLimits = DEFAULT_TASK_LOAD_LIMITS,
) -> tuple[AnnotationTask, ...]:
    task_path = Path(path)
    try:
        if any(part.startswith("__") for part in task_path.parts[:-1]) or (
            task_path.name.startswith("__") and task_path.is_dir()
        ):
            raise AnnotationTaskConfigError(f"ignored annotation task directory: {task_path}")
        if not task_path.exists():
            raise AnnotationTaskConfigError(f"annotation task path does not exist: {task_path}")
        if task_path.is_dir():
            patterns = _normalize_include(include, limits)
            files = task_files(task_path, patterns, limits)
            if not files:
                raise AnnotationTaskConfigError(
                    f"annotation task folder has no matching files: {task_path}"
                )
        else:
            files = (task_path,)
        budget = DocumentReadBudget(max_total_bytes=limits.max_total_bytes)
        expansion = TaskExpansionBudget(limits)
        tasks: list[AnnotationTask] = []
        for source in files:
            tasks.extend(
                _load_task_file(
                    source,
                    limits,
                    budget,
                    expansion,
                    limits.max_tasks - len(tasks),
                )
            )
        return tuple(tasks)
    except (ConfigurationError, OSError, ValueError) as exc:
        if isinstance(exc, AnnotationTaskConfigError):
            raise
        raise AnnotationTaskConfigError(
            f"could not load annotation tasks {task_path}: {exc}"
        ) from exc


def annotation_response_schema(
    tasks: Sequence[AnnotationTask], *, allow_extra_annotations: bool = False
) -> Mapping[str, Any]:
    if not isinstance(allow_extra_annotations, bool):
        raise AnnotationTaskConfigError("allow_extra_annotations must be a boolean")
    normalized_tasks = _normalize_tasks(tasks)
    annotations_properties = {
        task.output_field: _schema_for_task(task) for task in normalized_tasks
    }
    return MappingProxyType(
        {
            "type": "object",
            "properties": MappingProxyType(
                {
                    "records": MappingProxyType(
                        {
                            "type": "array",
                            "items": MappingProxyType(
                                {
                                    "type": "object",
                                    "properties": MappingProxyType(
                                        {
                                            "id": MappingProxyType({"type": "string"}),
                                            "annotations": MappingProxyType(
                                                {
                                                    "type": "object",
                                                    "properties": _freeze_value(
                                                        annotations_properties
                                                    ),
                                                    "required": tuple(
                                                        task.output_field
                                                        for task in normalized_tasks
                                                    ),
                                                    "additionalProperties": allow_extra_annotations,
                                                }
                                            ),
                                        }
                                    ),
                                    "required": ("id", "annotations"),
                                    "additionalProperties": False,
                                }
                            ),
                        }
                    )
                }
            ),
            "required": ("records",),
            "additionalProperties": False,
        }
    )


def _load_task_file(
    path: Path,
    limits: TaskLoadLimits,
    budget: DocumentReadBudget,
    expansion: TaskExpansionBudget,
    remaining_tasks: int,
) -> tuple[AnnotationTask, ...]:
    payload = load_document(path, limits=limits.document_limits, read_budget=budget)
    expansion.charge(payload, path)
    if payload is None:
        raise AnnotationTaskConfigError(f"annotation task file is empty: {path}")
    values = (
        payload.get("tasks") if isinstance(payload, Mapping) and "tasks" in payload else payload
    )
    count = len(values) if isinstance(values, Sequence) and not isinstance(values, str) else 1
    check_task_limit(
        limits.max_tasks - remaining_tasks + count,
        limits.max_tasks,
        "max_tasks",
        path,
    )
    return parse_tasks(payload, source=path.as_posix())


def parse_tasks(
    value: object,
    *,
    source: str = "annotation tasks",
) -> tuple[AnnotationTask, ...]:
    if isinstance(value, Mapping):
        mapping = cast(Mapping[str, Any], value)
        _validate_mapping_keys(mapping, source)
        if "tasks" in mapping:
            sequence = _expect_sequence(mapping.get("tasks"), f"{source}.tasks")
            return tuple(
                AnnotationTask.from_mapping(item, path=f"{source}.tasks[{index}]")
                for index, item in enumerate(sequence)
            )
        return (AnnotationTask.from_mapping(mapping, path=source),)
    sequence = _expect_sequence(value, source)
    return tuple(
        AnnotationTask.from_mapping(item, path=f"{source}[{index}]")
        for index, item in enumerate(sequence)
    )


def _normalize_tasks(tasks: Sequence[AnnotationTask]) -> tuple[AnnotationTask, ...]:
    if not isinstance(tasks, Sequence):
        raise AnnotationTaskConfigError("tasks must be a sequence")
    normalized = tuple(tasks)
    if not normalized:
        raise AnnotationTaskConfigError("tasks must not be empty")
    seen_fields: set[str] = set()
    for task in normalized:
        if not isinstance(task, AnnotationTask):
            raise AnnotationTaskConfigError("tasks must contain only AnnotationTask instances")
        if task.output_field in seen_fields:
            raise AnnotationTaskConfigError(
                f"tasks must have unique output_field values: {task.output_field!r}"
            )
        seen_fields.add(task.output_field)
    return normalized


def _schema_for_task(task: AnnotationTask) -> Mapping[str, Any]:
    if task.output_type == "string":
        schema: dict[str, Any] = {"type": "string"}
        if task.vocabulary:
            schema["enum"] = tuple(item.value for item in task.vocabulary)
        return _nullable_schema(schema, task.nullable)
    if task.output_type == "integer":
        return _nullable_schema({"type": "integer"}, task.nullable)
    if task.output_type == "float":
        return _nullable_schema({"type": "number"}, task.nullable)
    if task.output_type == "boolean":
        return _nullable_schema({"type": "boolean"}, task.nullable)
    if task.output_type == "array_of_strings":
        item_schema: dict[str, Any] = {"type": "string"}
        if task.vocabulary:
            item_schema["enum"] = tuple(item.value for item in task.vocabulary)
        return _nullable_schema(
            {"type": "array", "items": MappingProxyType(item_schema)}, task.nullable
        )
    return _nullable_schema({"type": "object"}, task.nullable)


def _nullable_schema(schema: dict[str, Any], nullable: bool) -> Mapping[str, Any]:
    if nullable:
        schema["type"] = (schema["type"], "null")
        if "enum" in schema:
            schema["enum"] = (*schema["enum"], None)
    return MappingProxyType(schema)


def _parse_bool(value: object, path: str) -> bool:
    if not isinstance(value, bool):
        raise AnnotationTaskConfigError(f"{path} must be a boolean")
    return value


def _parse_vocabulary(value: object, path: str) -> tuple[VocabularyItem, ...]:
    if value is None:
        return ()
    sequence = _expect_sequence(value, path)
    return tuple(
        VocabularyItem.from_value(item, path=f"{path}[{index}]")
        for index, item in enumerate(sequence)
    )


def _parse_rules(value: object, path: str) -> tuple[str, ...]:
    if value is None:
        return ()
    sequence = _expect_sequence(value, path)
    rules: list[str] = []
    for index, item in enumerate(sequence):
        rules.append(_required_string(item, f"{path}[{index}]"))
    return tuple(rules)


def _parse_output_type(value: object, path: str) -> TaskOutputType:
    text = _required_string(value, path)
    if text not in _OUTPUT_TYPES:
        raise AnnotationTaskConfigError(
            f"{path} must be one of: " + ", ".join(sorted(_OUTPUT_TYPES))
        )
    return cast(TaskOutputType, text)


def _normalize_include(include: str | Sequence[str], limits: TaskLoadLimits) -> tuple[str, ...]:
    if isinstance(include, str):
        patterns = (include,)
    elif isinstance(include, Sequence):
        check_task_limit(
            len(include), limits.max_include_patterns, "max_include_patterns", Path(".")
        )
        patterns = tuple(include)
    else:
        raise AnnotationTaskConfigError("include must be a string or sequence of strings")
    if not patterns:
        raise AnnotationTaskConfigError("include must not be empty")
    for pattern in patterns:
        _validate_non_empty_string(pattern, "include item")
    return patterns


def _expect_mapping(value: object, path: str) -> Mapping[str, Any]:
    return _expect_mapping_impl(value, path, error_cls=AnnotationTaskConfigError)


def _expect_sequence(value: object, path: str) -> Sequence[object]:
    return _expect_sequence_impl(value, path, error_cls=AnnotationTaskConfigError)


def _optional_mapping(value: object, path: str) -> Mapping[str, Any]:
    return _optional_mapping_impl(value, path, error_cls=AnnotationTaskConfigError)


def _required_string(value: object, path: str) -> str:
    return _required_string_impl(value, path, error_cls=AnnotationTaskConfigError)


def _optional_string(value: object, path: str) -> str | None:
    return _optional_string_impl(value, path, error_cls=AnnotationTaskConfigError)


def _validate_non_empty_string(value: object, path: str) -> None:
    _validate_non_empty_string_impl(value, path, error_cls=AnnotationTaskConfigError)


def _freeze_mapping(value: Mapping[str, Any], path: str) -> Mapping[str, Any]:
    return _freeze_mapping_impl(value, path, error_cls=AnnotationTaskConfigError)


def _freeze_value(value: object) -> object:
    return _freeze_value_impl(value)


def _validate_mapping_keys(value: object, path: str) -> None:
    validate_mapping_keys(value, path, error_cls=AnnotationTaskConfigError)
