
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

from lmpool.config import PoolConfig
from lmpool.errors import ConfigurationError
from lmpool.planning.budget import AdditionalInputCapacity
from lmpool.planning.estimator import CharacterTokenEstimator, TokenEstimator, build_estimator
from lmpool.pool import additional_input_capacity_from_config
from lmpool.request import CompletionRequest, Message, Part
from lmpool.structured import StructuredOutputSpec
from lmpool.validation import require_finite_number, require_positive_int

from lmpool_annotation._batching import BatchPlanner
from lmpool_annotation._prompts import AnnotationPromptProfile, PromptRenderer
from lmpool_annotation._records import AnnotationBatch, AnnotationRecord, normalize_records
from lmpool_annotation._tasks import AnnotationTask, annotation_response_schema
from lmpool_annotation._validation import (
    AnnotationRecordResult,
    AnnotationValidationError,
    OutputValidator,
)

DEFAULT_BATCH_INPUT_TOKENS = 9_000
_PLANNING_SAFETY_FACTOR = 0.9

PoolResultValidator = Callable[[str | None, str], str | None]
GroupMaterializer = Callable[[Part, Mapping[str, str | None], TokenEstimator], Part]


@dataclass(frozen=True, slots=True)
class AnnotationBatchingOptions:
    batch_input_tokens: int = DEFAULT_BATCH_INPUT_TOKENS
    hard_record_tokens: int | None = None
    max_records: int | None = None
    oversized_record: str = "error"
    content_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_positive_int(
            self.batch_input_tokens, "batch_input_tokens", error_cls=ConfigurationError
        )
        for name in ("hard_record_tokens", "max_records"):
            value = getattr(self, name)
            if value is not None:
                require_positive_int(value, name, error_cls=ConfigurationError)
        if isinstance(self.content_fields, (str, bytes)) or not all(
            isinstance(value, str) and value for value in self.content_fields
        ):
            raise ConfigurationError("content_fields must contain non-empty strings")
        object.__setattr__(self, "content_fields", tuple(self.content_fields))
        if self.oversized_record not in {"error", "truncate"}:
            raise ConfigurationError("oversized_record must be error or truncate")


@dataclass(frozen=True, slots=True)
class AnnotationSequencing:
    output_field: str
    max_previous_records: int = 20
    max_tokens: int = 2000
    heading: str = "Previous context"
    instruction: str = "Use it only when relevant."

    @classmethod
    def schema(cls) -> dict[str, Any]:
        properties: dict[str, Any] = {}
        for item in fields(cls):
            properties[item.name] = (
                {"type": "integer", "minimum": 1}
                if item.name in {"max_previous_records", "max_tokens"}
                else {"type": "string", "minLength": 1}
            )
            if item.default is not MISSING:
                properties[item.name]["default"] = item.default
        return {
            "type": ["object", "null"],
            "properties": properties,
            "required": ["output_field"],
            "additionalProperties": False,
        }

    def __post_init__(self) -> None:
        for name in ("output_field", "heading", "instruction"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ConfigurationError(f"sequencing.{name} must be a non-empty string")
        for name in ("max_previous_records", "max_tokens"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ConfigurationError(f"sequencing.{name} must be a positive integer")

    def to_metadata(self) -> dict[str, Any]:
        return {
            "output_field": self.output_field,
            "max_previous_records": self.max_previous_records,
            "max_tokens": self.max_tokens,
            "heading": self.heading,
            "instruction": self.instruction,
        }


@dataclass(frozen=True, slots=True)
class AnnotationPlanningContext:
    estimator: TokenEstimator
    options: AnnotationBatchingOptions

    @classmethod
    def from_pool_config(
        cls,
        config: PoolConfig,
        *,
        fixed_messages: Sequence[Message],
        max_output_tokens: int | None = None,
        context_reserve_tokens: int = 0,
        hard_record_tokens: int | None = None,
        max_records: int | None = None,
        oversized_record: str = "error",
        content_fields: tuple[str, ...] = (),
    ) -> AnnotationPlanningContext:
        if context_reserve_tokens < 0:
            raise ConfigurationError("context_reserve_tokens must be non-negative")
        estimator = build_estimator(config)
        capacity = additional_input_capacity_from_config(
            config,
            estimator=estimator,
            fixed_messages=fixed_messages,
            max_output_tokens=max_output_tokens,
        )
        return cls.from_capacity(
            capacity,
            estimator=estimator,
            context_reserve_tokens=context_reserve_tokens,
            hard_record_tokens=hard_record_tokens,
            max_records=max_records,
            oversized_record=oversized_record,
            content_fields=content_fields,
        )

    @classmethod
    def from_capacity(
        cls,
        capacity: AdditionalInputCapacity,
        *,
        estimator: TokenEstimator,
        context_reserve_tokens: int = 0,
        capacity_fraction: float = _PLANNING_SAFETY_FACTOR,
        batch_input_tokens: int | None = None,
        hard_record_tokens: int | None = None,
        max_records: int | None = None,
        oversized_record: str = "error",
        content_fields: tuple[str, ...] = (),
    ) -> AnnotationPlanningContext:
        if type(context_reserve_tokens) is not int or context_reserve_tokens < 0:
            raise ConfigurationError("context_reserve_tokens must be a non-negative integer")
        require_finite_number(
            capacity_fraction,
            "capacity_fraction",
            error_cls=ConfigurationError,
            exclusive_minimum=0,
        )
        if capacity_fraction > 1:
            raise ConfigurationError("capacity_fraction must be at most 1")
        safe_batch_tokens = int(
            (capacity.failover_safe_tokens - context_reserve_tokens) * capacity_fraction
        )
        if safe_batch_tokens < 1:
            raise ConfigurationError(
                "pool capacity leaves no room for annotation batches; raise capacity or "
                "reduce max_output_tokens / context_reserve_tokens"
            )
        for name, value in (
            ("batch_input_tokens", batch_input_tokens),
            ("hard_record_tokens", hard_record_tokens),
        ):
            if value is not None:
                require_positive_int(value, name, error_cls=ConfigurationError)
                if value > safe_batch_tokens:
                    raise ConfigurationError(
                        f"{name} exceeds safe annotation capacity {safe_batch_tokens}"
                    )
        if batch_input_tokens is not None:
            safe_batch_tokens = batch_input_tokens
        return cls(
            estimator=estimator,
            options=AnnotationBatchingOptions(
                batch_input_tokens=safe_batch_tokens,
                hard_record_tokens=hard_record_tokens
                if hard_record_tokens is not None
                else safe_batch_tokens,
                max_records=max_records,
                oversized_record=oversized_record,
                content_fields=content_fields,
            ),
        )

    @classmethod
    def in_memory(
        cls,
        *,
        estimator: TokenEstimator | None = None,
        options: AnnotationBatchingOptions | None = None,
    ) -> AnnotationPlanningContext:
        return cls(
            estimator=estimator if estimator is not None else CharacterTokenEstimator(),
            options=options if options is not None else AnnotationBatchingOptions(),
        )


@dataclass(frozen=True, slots=True)
class PreparedAnnotation:
    request: CompletionRequest
    batch: AnnotationBatch
    tasks: tuple[AnnotationTask, ...]
    allow_extra_annotations: bool = False

    @property
    def batch_id(self) -> str:
        return self.batch.id

    @property
    def partition_id(self) -> str | None:
        return self.batch.partition_id

    @property
    def record_ids(self) -> tuple[str, ...]:
        return self.batch.record_ids

    @property
    def task_fields(self) -> tuple[str, ...]:
        return tuple(task.output_field for task in self.tasks)

    def validate(self, content: str) -> Any:
        validator = OutputValidator(allow_extra_annotations=self.allow_extra_annotations)
        return validator.validate(batch=self.batch, tasks=self.tasks, response={"content": content})

    def validator(self) -> PoolResultValidator:
        def check(part_id: str | None, content: str) -> str | None:
            if part_id is not None and part_id != self.batch.id:
                return "annotation response has no matching record part"
            try:
                self.validate(content)
            except AnnotationValidationError as exc:
                return str(exc)
            return None

        return check

    def decode(self, content: str) -> tuple[AnnotationRecordResult, ...]:
        return tuple(self.validate(content).records)


@dataclass(frozen=True, slots=True)
class PreparedAnnotations:
    name: str
    request: CompletionRequest
    groups: tuple[PreparedAnnotation, ...]
    sequencing: AnnotationSequencing | None = None
    dependencies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    dependency_inputs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sequencing is not None and self.sequencing.output_field not in {
            task.output_field for group in self.groups for task in group.tasks
        }:
            raise ConfigurationError(
                "sequencing.output_field must name an annotation task output_field"
            )
        if self.sequencing is None and (self.dependencies or self.dependency_inputs):
            raise ConfigurationError("dependency edges require an explicit AnnotationSequencing")

    def __len__(self) -> int:
        return len(self.groups)

    def group(self, part_id: str) -> PreparedAnnotation:
        for group in self.groups:
            if group.batch_id == part_id:
                return group
        raise ConfigurationError(f"no prepared annotation group for part {part_id!r}")

    def validator(self) -> PoolResultValidator:
        by_id = {group.batch_id: group.validator() for group in self.groups}

        def check(part_id: str | None, content: str) -> str | None:
            validator = None if part_id is None else by_id.get(part_id)
            if validator is None:
                return "annotation response has no matching record part"
            return validator(part_id, content)

        return check

    def decode(
        self,
        responses: Mapping[str, str],
        *,
        allow_partial: bool = False,
    ) -> tuple[AnnotationRecordResult, ...]:
        records: list[AnnotationRecordResult] = []
        missing: list[str] = []
        for group in self.groups:
            content = responses.get(group.batch_id)
            if content is None:
                missing.append(group.batch_id)
                continue
            records.extend(group.decode(content))
        if missing and not allow_partial:
            raise AnnotationValidationError(
                "no accepted annotation response for batches: " + ", ".join(sorted(missing))
            )
        return tuple(records)

    def materializer(self) -> GroupMaterializer | None:
        if self.sequencing is None:
            return None
        return _context_materializer(self.sequencing)


def prepare_annotation_messages(
    *, tasks: Sequence[AnnotationTask], prompt: AnnotationPromptProfile | None = None
) -> tuple[Message, ...]:
    return PromptRenderer(profile=prompt).render_run_messages(tasks=tasks)


def prepare_annotations(
    *,
    tasks: Sequence[AnnotationTask],
    records: Sequence[AnnotationRecord | Mapping[str, Any]],
    planning: AnnotationPlanningContext | None = None,
    prompt: AnnotationPromptProfile | None = None,
    sequencing: AnnotationSequencing | None = None,
    name: str = "annotations",
    max_output_tokens: int | None = None,
    id_field: str = "id",
    partition_field: str = "partition_id",
    order_fields: Sequence[str] = (),
    allow_extra_annotations: bool = False,
) -> PreparedAnnotations:
    normalized_tasks = _require_tasks(tasks)
    if sequencing is not None and sequencing.output_field not in {
        task.output_field for task in normalized_tasks
    }:
        raise ConfigurationError(
            "sequencing.output_field must name an annotation task output_field"
        )
    normalized_records = normalize_records(
        records,
        id_field=id_field,
        partition_field=partition_field,
        order_fields=order_fields,
    )
    if not normalized_records:
        raise ConfigurationError("records contains no annotation records")
    duplicate_ids = _duplicates(record.id for record in normalized_records)
    if duplicate_ids:
        raise ConfigurationError("record ids must be unique: " + ", ".join(duplicate_ids))
    context = planning if planning is not None else AnnotationPlanningContext.in_memory()
    planner = BatchPlanner(
        batch_input_tokens=context.options.batch_input_tokens,
        hard_record_tokens=context.options.hard_record_tokens,
        max_records=context.options.max_records,
        oversized_record=context.options.oversized_record,
        content_fields=context.options.content_fields,
        estimator=context.estimator,
    )
    try:
        batches = planner.plan(normalized_records)
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError(f"Could not batch annotation records: {exc}") from exc
    messages = prepare_annotation_messages(tasks=normalized_tasks, prompt=prompt)
    schema = annotation_response_schema(
        normalized_tasks, allow_extra_annotations=allow_extra_annotations
    )
    task_fields = tuple(task.output_field for task in normalized_tasks)
    sequencing_metadata = None if sequencing is None else sequencing.to_metadata()
    parts = tuple(
        Part(
            id=batch.id,
            content=_compact_json(
                {"records": [record.to_prompt_dict() for record in batch.records]}
            ),
            splittable=False,
            metadata={
                **batch.annotation_metadata(task_fields=task_fields),
                "annotation_context": sequencing_metadata,
            },
        )
        for batch in batches
    )
    request = CompletionRequest(
        messages=messages,
        parts=parts,
        splittable=False,
        response_format=StructuredOutputSpec(
            name=f"{name}_annotations", schema=schema, strict=not allow_extra_annotations
        ),
        max_output_tokens=max_output_tokens,
        metadata={"job_name": name, "job_kind": "annotation"},
    )
    groups = tuple(
        PreparedAnnotation(
            request=request,
            batch=batch,
            tasks=normalized_tasks,
            allow_extra_annotations=allow_extra_annotations,
        )
        for batch in batches
    )
    dependencies: dict[str, tuple[str, ...]] = {}
    dependency_inputs: dict[str, tuple[str, ...]] = {}
    if sequencing is not None:
        previous_by_partition: dict[str | None, str] = {}
        history_by_partition: dict[str | None, list[str]] = {}
        for batch in batches:
            previous = previous_by_partition.get(batch.partition_id)
            dependencies[batch.id] = () if previous is None else (previous,)
            history = history_by_partition.setdefault(batch.partition_id, [])
            dependency_inputs[batch.id] = tuple(history)
            history.append(batch.id)
            previous_by_partition[batch.partition_id] = batch.id
    return PreparedAnnotations(
        name=name,
        request=request,
        groups=groups,
        sequencing=sequencing,
        dependencies=dependencies,
        dependency_inputs=dependency_inputs,
    )


def _context_materializer(sequencing: AnnotationSequencing) -> GroupMaterializer:
    def materialize(
        part: Part,
        outputs: Mapping[str, str | None],
        estimator: TokenEstimator,
    ) -> Part:
        try:
            payload = json.loads(part.content)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Annotation batch input is not JSON") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Annotation batch input must be a JSON object")
        selected_records: list[dict[str, Any]] = []
        for output in outputs.values():
            if output is None:
                continue
            try:
                value = json.loads(output)
            except json.JSONDecodeError as exc:
                raise RuntimeError("Accepted annotation context output is not JSON") from exc
            rows = value.get("records") if isinstance(value, Mapping) else None
            if not isinstance(rows, list):
                raise RuntimeError("Accepted annotation context output has no records array")
            for row in rows:
                annotations = row.get("annotations") if isinstance(row, Mapping) else None
                record_id = row.get("id") if isinstance(row, Mapping) else None
                if not isinstance(record_id, str) or not isinstance(annotations, Mapping):
                    raise RuntimeError("Accepted annotation context record is malformed")
                if sequencing.output_field not in annotations:
                    raise RuntimeError(
                        f"Accepted annotation context is missing field {sequencing.output_field!r}"
                    )
                selected_records.append(
                    {"id": record_id, sequencing.output_field: annotations[sequencing.output_field]}
                )
        selected = selected_records[-sequencing.max_previous_records :]
        while selected and estimator.count_text(_compact_json(selected)) > sequencing.max_tokens:
            selected.pop(0)
        payload["previous_context"] = {
            "heading": sequencing.heading,
            "instruction": sequencing.instruction,
            "records": selected,
        }
        return Part(
            id=part.id,
            content=_compact_json(payload),
            splittable=False,
            metadata=part.metadata,
        )

    return materialize


def _require_tasks(tasks: Sequence[AnnotationTask]) -> tuple[AnnotationTask, ...]:
    normalized = tuple(tasks)
    if not normalized:
        raise ConfigurationError("tasks must contain at least one annotation task")
    seen: set[str] = set()
    for task in normalized:
        if not isinstance(task, AnnotationTask):
            raise ConfigurationError("tasks must contain only AnnotationTask instances")
        if task.output_field in seen:
            raise ConfigurationError(
                f"tasks must have unique output_field values: {task.output_field!r}"
            )
        seen.add(task.output_field)
    return normalized


def _duplicates(values: Any) -> tuple[str, ...]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return tuple(sorted(duplicates))


def _compact_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


__all__ = [
    "AnnotationBatchingOptions",
    "AnnotationPlanningContext",
    "AnnotationSequencing",
    "PreparedAnnotation",
    "PreparedAnnotations",
    "prepare_annotation_messages",
    "prepare_annotations",
]
