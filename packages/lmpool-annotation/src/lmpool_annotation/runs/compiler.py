from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from lmpool.config import load_pool_config
from lmpool.documents import parse_yaml
from lmpool.errors import ConfigurationError
from lmpool.planning.estimator import build_estimator
from lmpool.request_options import RequestOptions, Unset, request_options_schema
from lmpool_runs.compilers import (
    CompiledJob,
    IdentityJobProjections,
    InlineDocumentResolution,
    JobKindDescriptor,
    compilation_capacity,
)
from lmpool_runs.declarative import DeclarativeJobSpec, JobKind
from lmpool_runs.envelope import CompilerIdentity
from lmpool_runs.job_schema import pool_selector_schema
from lmpool_runs.resolution import JobSourceResolver

from lmpool_annotation import (
    AnnotationBatchingPolicy,
    AnnotationPlanningContext,
    AnnotationPromptProfile,
    AnnotationRecord,
    AnnotationSequencing,
    AnnotationTask,
    AnnotationValidationPolicy,
    PreparedAnnotations,
    annotation_response_schema,
    normalize_records,
    parse_tasks,
    prepare_annotation_messages,
    prepare_annotations,
)

_ANNOTATION_REQUEST_FIELDS = (
    "max_output_tokens",
    "temperature",
    "reasoning_effort",
    "preferences",
    "output_token_expansion",
)

_ANNOTATION_DESCRIPTOR = JobKindDescriptor(
    kind=JobKind.ANNOTATION,
    title="Annotation",
    description="Apply typed annotation tasks to dataset records with validated outputs.",
    request_fields=_ANNOTATION_REQUEST_FIELDS,
    configuration_fields=("batching", "sequencing", "validation", "prompt"),
    config_schema={
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "lmpool annotation job",
        "type": "object",
        "required": ["name", "kind", "pool", "job"],
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "kind": {"const": JobKind.ANNOTATION.value},
            "pool": pool_selector_schema(),
            "job": {
                "type": "object",
                "required": ["tasks", "source"],
                "properties": {
                    "tasks": {"type": ["object", "array"]},
                    "source": {
                        "type": "object",
                        "required": ["kind", "path"],
                        "properties": {
                            "kind": {"enum": ["yaml", "jsonl", "folder"]},
                            "path": {"type": "string", "minLength": 1},
                        },
                        "additionalProperties": True,
                    },
                    "prompt": AnnotationPromptProfile.schema(),
                    "batching": AnnotationBatchingPolicy.schema(),
                    "validation": AnnotationValidationPolicy.schema(),
                    "sequencing": AnnotationSequencing.schema(),
                    "execution": {
                        "type": "object",
                        "properties": {"max_output_tokens": False},
                        "additionalProperties": True,
                    },
                    "request": request_options_schema(supported_fields=_ANNOTATION_REQUEST_FIELDS),
                    "max_output_tokens": False,
                },
                "additionalProperties": True,
            },
        },
        "additionalProperties": True,
    },
    input_ports={
        "records": {"type": "array", "items": {"type": "object"}},
        "tasks": {"type": "array", "items": {"type": "object"}},
    },
    output_ports={
        "annotations": {"type": "array", "items": {"type": "object"}},
        "records": {"type": "array", "items": {"type": "object"}},
    },
    ui_hints={"editor": "annotation", "icon": "tags", "category": "judgement"},
    projections=("progress", "result", "records"),
    weighted_progress="records",
    capabilities=(
        "progress_projection",
        "result_projection",
        "weighted_progress",
        "artifact_inputs",
        "record_lineage",
        "sequenced_context",
        "validated_output",
    ),
)


class AnnotationCompiler(IdentityJobProjections, InlineDocumentResolution):
    kind: str = JobKind.ANNOTATION
    identity = CompilerIdentity(name="lmpool.annotation", contract_version=3)

    def validate_defaults(self, job: Mapping[str, Any]) -> None:
        if "batching" in job:
            AnnotationBatchingPolicy.from_mapping(job["batching"])
        if "validation" in job:
            AnnotationValidationPolicy.from_mapping(job["validation"])
        if "sequencing" in job:
            _sequencing(job)
        if "prompt" in job:
            _prompt_profile(job["prompt"])

    def descriptor(self) -> JobKindDescriptor:
        return _ANNOTATION_DESCRIPTOR

    def resolve_job(
        self,
        job: Mapping[str, Any],
        *,
        spec: DeclarativeJobSpec,
        resolver: JobSourceResolver,
    ) -> Mapping[str, Any]:
        resolved = dict(job)
        tasks_value = job.get("tasks")
        if isinstance(tasks_value, str) or (
            isinstance(tasks_value, Mapping) and "root" in tasks_value
        ):
            tasks = _tasks(tasks_value, resolver.root, resolver=resolver)
            resolved["tasks"] = [task.to_config_dict() for task in tasks]
        source = job.get("source")
        if isinstance(source, Mapping) and source.get("kind") != "inline":
            records, source_path = _read_source_for_resolution(
                cast(Mapping[str, Any], source), resolver
            )
            resolved["source"] = {
                **cast(Mapping[str, Any], dict(source)),
                "kind": "inline",
                "records": records,
                "resolved_from": str(source_path),
            }
        return resolved

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob:
        root = spec.document_path.parent if spec.document_path else Path.cwd()
        if "execution" in spec.job:
            _output_tokens(spec.job)
            raise ConfigurationError(
                "annotation policy uses job.batching / job.sequencing "
                "and root execution.max_parallel_parts"
            )
        allowed = {
            "tasks",
            "source",
            "prompt",
            "request",
            "batching",
            "sequencing",
            "validation",
            "partition_by",
            "order_by",
            "metadata",
            "extensions",
            "max_output_tokens",
        }
        unsupported = sorted(spec.job.keys() - allowed)
        if unsupported:
            raise ConfigurationError(
                f"annotation job contains unsupported fields: {', '.join(unsupported)}"
            )
        self.validate_defaults(spec.job)
        tasks = _tasks(spec.job.get("tasks"), root)
        records = _records(spec.job.get("source"), root, spec.job)
        prompt = _prompt_profile(spec.job.get("prompt"))
        sequencing = _sequencing(spec.job)
        max_output_tokens = _output_tokens(spec.job)
        batching = AnnotationBatchingPolicy.from_mapping(spec.job.get("batching", {}))
        validation = AnnotationValidationPolicy.from_mapping(spec.job.get("validation", {}))
        config = spec.compile_pool_config
        if config is None:
            if spec.pool_path is None:
                raise ConfigurationError("annotation jobs require a pool")
            config = load_pool_config(spec.pool_path, limits=spec.document_limits)
        messages = prepare_annotation_messages(tasks=tasks, prompt=prompt)
        estimator = build_estimator(config)
        capacity = compilation_capacity(
            config,
            estimator=estimator,
            fixed_messages=messages,
            max_output_tokens=max_output_tokens,
        )
        reserve = (
            0
            if sequencing is None
            else sequencing.max_tokens
            + estimator.count_text(
                _compact_json(
                    {
                        "previous_context": {
                            "heading": sequencing.heading,
                            "instruction": sequencing.instruction,
                            "records": [],
                        }
                    }
                )
            )
        )
        planning = AnnotationPlanningContext.from_capacity(
            capacity,
            estimator=estimator,
            context_reserve_tokens=reserve,
            **batching.to_config_dict(),
            content_fields=_content_fields(spec.job.get("source")),
        )
        prepared: PreparedAnnotations = prepare_annotations(
            tasks=tasks,
            records=records,
            planning=planning,
            prompt=prompt,
            sequencing=sequencing,
            name=spec.name,
            max_output_tokens=max_output_tokens,
            allow_extra_annotations=validation.allow_extra_annotations,
        )
        options = RequestOptions.from_mapping(spec.job.get("request", {}))
        schema = annotation_response_schema(
            tasks, allow_extra_annotations=validation.allow_extra_annotations
        )
        task_fields = prepared.groups[0].task_fields
        request = options.apply(prepared.request)
        return CompiledJob(
            request=request,
            validator=prepared.validator(),
            validator_id=f"lmpool.annotation:{spec.name}:{','.join(task_fields)}",
            dependencies=dict(prepared.dependencies),
            dependency_inputs=dict(prepared.dependency_inputs),
            dependency_materializer=prepared.materializer(),
            dependency_materializer_id=(
                None
                if sequencing is None
                else f"lmpool.annotation.context:{sequencing.output_field}"
            ),
            output_schema=schema,
            max_parallel_parts=spec.execution.max_parallel_parts,
            semantic_identity={
                "messages": [
                    {"role": message.role, "content": message.content} for message in messages
                ],
                "records": [
                    {
                        "id": record.id,
                        "fields": dict(record.fields),
                        "partition_id": record.partition_id,
                        "order_key": list(record.order_key),
                        "metadata": dict(record.metadata),
                        "extra": dict(record.extra),
                    }
                    for record in records
                ],
                "tasks": [task.to_config_dict() for task in tasks],
                "context": None if sequencing is None else sequencing.to_metadata(),
                "request": {
                    "max_output_tokens": max_output_tokens,
                    "reasoning_effort": request.reasoning_effort,
                },
                "batching": batching.to_config_dict(),
                "validation": {"allow_extra_annotations": validation.allow_extra_annotations},
                "response_schema": schema,
            },
        )

    def compile_graph_node(
        self, spec: DeclarativeJobSpec, inputs: Mapping[str, CompiledJob]
    ) -> CompiledJob:
        if "records" not in inputs:
            return self.compile(spec)
        base_job = dict(spec.job)
        upstream_compiled = inputs["records"]
        provisional_records = [
            {"id": part.id, "text": f"Pending accepted upstream output for {part.id}"}
            for part in upstream_compiled.request.parts
        ] or [{"id": "pending-1", "text": "Pending accepted upstream record"}]
        existing_source = base_job.get("source")
        source_options = (
            {
                key: value
                for key, value in cast(Mapping[str, Any], existing_source).items()
                if key not in {"kind", "path", "records", "resolved_from"}
            }
            if isinstance(existing_source, Mapping)
            else {}
        )
        provisional_job = {
            **base_job,
            "source": {
                **source_options,
                "kind": "inline",
                "records": provisional_records,
            },
        }
        template = self.compile(replace(spec, job=provisional_job))

        def materialize(values: Mapping[str, Any]) -> Mapping[str, Any]:
            if "records" not in values:
                raise ConfigurationError(
                    "annotation graph node requires an upstream 'records' binding"
                )
            records = _materialize_upstream_records(values["records"])
            return {
                **base_job,
                "source": {
                    **source_options,
                    "kind": "inline",
                    "records": records,
                },
            }

        return replace(
            template,
            input_schemas={"records": {}},
            graph_input_materializer=materialize,
            graph_input_materializer_id="lmpool.annotation.records-input:1",
        )

    def project_result(self, result: object) -> object:
        items = getattr(result, "items", None)
        if not isinstance(items, Mapping):
            return result
        records: list[Mapping[str, Any]] = []
        for content in items.values():
            if not isinstance(content, str):
                continue
            payload = json.loads(content)
            rows = payload.get("records") if isinstance(payload, Mapping) else None
            if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
                records.extend(row for row in rows if isinstance(row, Mapping))
        return tuple(records)


def _tasks(
    value: object,
    root: Path,
    *,
    resolver: JobSourceResolver | None = None,
) -> tuple[AnnotationTask, ...]:
    resolver = resolver or JobSourceResolver(root)
    if isinstance(value, str) or isinstance(value, Mapping):
        if isinstance(value, str):
            task_root = value
            include = ("*.yaml", "*.yml")
            folder = (root / value).is_dir()
        else:
            data = cast(dict[str, Any], dict(value))
            task_root = data.get("root")
            include = data.get("include", ("*.yaml", "*.yml"))
            folder = True
        if not isinstance(task_root, str) or not task_root:
            raise ConfigurationError("job.tasks.root must be a non-empty path")
        documents = (
            resolver.folder_texts(task_root, include, target="job.tasks")
            if folder
            else [(task_root, resolver.text(task_root, target="job.tasks"))]
        )
        tasks: list[AnnotationTask] = []
        for name, content in documents:
            document = parse_yaml(content, source=name, limits=resolver.document_limits)
            tasks.extend(parse_tasks(document, source=name))
        return tuple(tasks)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(
            AnnotationTask.from_mapping(item, path=f"job.tasks[{index}]")
            for index, item in enumerate(value)
        )
    raise ConfigurationError("job.tasks must be a path, mapping, or task sequence")


def _records(value: object, root: Path, job: Mapping[str, Any]) -> tuple[AnnotationRecord, ...]:
    if not isinstance(value, Mapping):
        raise ConfigurationError("job.source must be a mapping")
    source = cast(dict[str, Any], dict(value))
    kind = source.get("kind")
    if kind == "inline":
        raw = source.get("records")
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ConfigurationError("inline annotation source must contain a record sequence")
    else:
        path_value = source.get("path")
        if kind not in {"yaml", "jsonl", "folder"} or not isinstance(path_value, str):
            raise ConfigurationError(
                "job.source.kind must be yaml, jsonl, or folder and path is required"
            )
        path = root / path_value
        try:
            raw = _read_source(kind, path, source, JobSourceResolver(root))
        except (OSError, ValueError) as exc:
            raise ConfigurationError(f"Could not load annotation source {path}: {exc}") from exc
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ConfigurationError("annotation source must contain a record sequence")
    mappings = _record_mappings(raw)
    id_field = source.get("id_field", "id")
    partition = job.get("partition_by", source.get("partition_by", "partition_id"))
    for name, value in (("id_field", id_field), ("partition_by", partition)):
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(f"job.source.{name} must be a non-empty string")
    order = job.get("order_by", source.get("order_by", ()))
    if not isinstance(order, Sequence) or isinstance(order, bytes):
        raise ConfigurationError("job.source.order_by must be a field name or sequence")
    order_values = (
        (order,) if isinstance(order, str) else tuple(order) if isinstance(order, Sequence) else ()
    )
    for item in order_values:
        if isinstance(item, Mapping) and item.get("direction", "ascending") != "ascending":
            raise ConfigurationError("job.order_by currently supports ascending direction only")
    order_fields = tuple(
        item.get("field") if isinstance(item, Mapping) else item for item in order_values
    )
    select = source.get("select")
    if any(not isinstance(value, str) or not value.strip() for value in order_fields):
        raise ConfigurationError("job.source.order_by must contain non-empty field names")
    if select is not None:
        if (
            not isinstance(select, Sequence)
            or isinstance(select, (str, bytes))
            or not all(isinstance(item, str) and item for item in select)
        ):
            raise ConfigurationError("job.source.select must contain non-empty field names")
        retained = {str(id_field), str(partition), *map(str, order_fields), *map(str, select)}
        mappings = [
            {key: item for key, item in record.items() if key in retained} for record in mappings
        ]
    records = normalize_records(
        mappings,
        id_field=str(id_field),
        partition_field=str(partition),
        order_fields=tuple(str(item) for item in order_fields),
    )
    return records


def _read_source(
    kind: object,
    path: Path,
    source: Mapping[str, Any],
    resolver: JobSourceResolver,
) -> object:
    if kind == "folder":
        include = source.get("include", ("**/*.txt", "**/*.md"))
        return [
            {
                "id": name,
                "text": content,
                "path": name,
            }
            for name, content in resolver.folder_texts(path, include, target="job.source")
        ]
    if kind == "jsonl":
        return resolver.jsonl_records(path, target="job.source")
    document = resolver.document(path, target="job.source")
    return document.get("records") if isinstance(document, Mapping) else document


def _read_source_for_resolution(
    source: Mapping[str, Any], resolver: JobSourceResolver
) -> tuple[list[Mapping[str, Any]], Path]:
    kind = source.get("kind")
    path_value = source.get("path")
    if kind not in {"yaml", "jsonl", "folder"} or not isinstance(path_value, str):
        raise ConfigurationError(
            "job.source.kind must be yaml, jsonl, or folder and path is required"
        )
    path = resolver.root / path_value
    try:
        raw = _read_source(kind, path, source, resolver)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Could not load annotation source {path}: {exc}") from exc
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ConfigurationError("annotation source must contain a record sequence")
    return _record_mappings(raw), path


def _record_mappings(raw: Sequence[object]) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ConfigurationError(f"annotation source record {index + 1} must be a mapping")
        records.append(cast(Mapping[str, Any], item))
    return records


def _prompt_profile(value: object) -> AnnotationPromptProfile:
    if value is None:
        return AnnotationPromptProfile()
    if not isinstance(value, Mapping):
        raise ConfigurationError("job.prompt must be a mapping")
    data = cast(dict[str, Any], dict(value))
    if data.keys() - {"system", "data_context", "rules", "metadata", "extensions"}:
        raise ConfigurationError(
            "job.prompt contains unsupported fields; context prompts use job.sequencing"
        )
    return AnnotationPromptProfile(
        system=data.get("system", AnnotationPromptProfile().system),
        data_context=data.get("data_context", ()),
        rules=data.get("rules", ()),
        metadata=data.get("metadata", {}),
        extra=data.get("extensions", {}),
    )


def _output_tokens(job: Mapping[str, Any]) -> int | None:
    execution = job.get("execution")
    if "max_output_tokens" in job or (
        isinstance(execution, Mapping) and "max_output_tokens" in execution
    ):
        raise ConfigurationError("annotation output caps must use job.request.max_output_tokens")
    options = RequestOptions.from_mapping(
        job.get("request", {}), path="job.request", supported_fields=_ANNOTATION_REQUEST_FIELDS
    )
    value = options.max_output_tokens
    return None if isinstance(value, Unset) else value


def _sequencing(job: Mapping[str, Any]) -> AnnotationSequencing | None:
    value = job.get("sequencing")
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ConfigurationError("job.sequencing must be a mapping or null")
    allowed = {"output_field", "max_previous_records", "max_tokens", "heading", "instruction"}
    if value.keys() - allowed:
        raise ConfigurationError("job.sequencing contains unsupported fields")
    if "output_field" not in value:
        raise ConfigurationError("job.sequencing.output_field is required")
    return AnnotationSequencing(**value)


def _content_fields(source: object) -> tuple[str, ...]:
    if not isinstance(source, Mapping):
        return ()
    value = cast(Mapping[str, Any], source).get("content_fields", ())
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or not all(isinstance(item, str) and item for item in value)
    ):
        raise ConfigurationError("job.source.content_fields must contain non-empty field names")
    return tuple(value)


def _materialize_upstream_records(raw: object) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if isinstance(raw, Mapping):
        batch_records: list[dict[str, Any]] = []
        all_annotation_batches = bool(raw)
        for value in raw.values():
            parsed: object = value
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    all_annotation_batches = False
                    break
            if isinstance(parsed, Mapping):
                parsed_map = cast(Mapping[str, Any], parsed)
                batch_rows = parsed_map.get("records")
                if isinstance(batch_rows, Sequence) and not isinstance(batch_rows, (str, bytes)):
                    for item in batch_rows:
                        if isinstance(item, Mapping):
                            batch_records.append(
                                _normalize_upstream_record_mapping(cast(Mapping[str, Any], item))
                            )
                        else:
                            all_annotation_batches = False
                            break
                else:
                    all_annotation_batches = False
                    break
            else:
                all_annotation_batches = False
                break
        if all_annotation_batches and batch_records:
            return batch_records
        for part_id, value in raw.items():
            text = (
                value
                if isinstance(value, str)
                else json.dumps(value, sort_keys=True, ensure_ascii=False)
            )
            records.append({"id": str(part_id), "text": text})
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for index, item in enumerate(raw):
            if isinstance(item, Mapping):
                records.append(
                    _normalize_upstream_record_mapping(
                        cast(Mapping[str, Any], item), fallback_id=f"record-{index + 1}"
                    )
                )
            else:
                records.append({"id": f"record-{index + 1}", "text": str(item)})
    elif isinstance(raw, str) and raw:
        records.append({"id": "record-1", "text": raw})
    if not records:
        raise ConfigurationError("upstream 'records' input produced zero annotation records")
    return records


def _normalize_upstream_record_mapping(
    item: Mapping[str, Any], *, fallback_id: str = "record-1"
) -> dict[str, Any]:
    record: dict[str, Any] = {
        str(key): value for key, value in item.items() if key != "annotations"
    }
    annotations = item.get("annotations")
    if isinstance(annotations, Mapping):
        for key, value in annotations.items():
            record.setdefault(str(key), value)
    record.setdefault("id", fallback_id)
    if "text" not in record:
        record["text"] = json.dumps(
            {key: value for key, value in record.items() if key != "id"},
            sort_keys=True,
            ensure_ascii=False,
        )
    return record


def _compact_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _duplicates(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return tuple(sorted(duplicates))


__all__ = ["AnnotationCompiler"]
