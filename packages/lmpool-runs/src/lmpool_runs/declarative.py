from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

from lmpool.config import PoolConfig, PoolKind, interpolate_value, parse_pool_config
from lmpool.documents import DEFAULT_DOCUMENT_LIMITS, DocumentLimits, parse_json, parse_yaml
from lmpool.errors import ConfigurationError, InvalidSourceError
from lmpool.reduction import ReductionOptions
from lmpool.request import CompletionRequest, Message, Part
from lmpool.request_options import RequestOptions, resolve_request_options
from lmpool.structured import StructuredOutputSpec
from lmpool.validation import expect_mapping, freeze_mapping

from .limits import DEFAULT_SOURCE_LIMITS, SourceLimits
from .resolution import JobSourceResolver, job_splittable, part_splittable
from .sources import load_file_part, load_folder_parts, load_zip_parts
from .stopping import ExecutionSpec


class JobKind(StrEnum):
    COMPLETION = "completion"
    ANNOTATION = "annotation"
    PANEL = "panel"
    GRAPH = "graph"


DEFAULT_STATE_PATH = ".lmpool/runs.db"


@dataclass(frozen=True, slots=True)
class StateSpec:
    backend: str = "sqlite"
    path: Path = Path(DEFAULT_STATE_PATH)


@dataclass(frozen=True, slots=True)
class ResumeSpec:
    enabled: bool = True
    default: str = "failed_and_unfinished"

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigurationError("resume.enabled must be a boolean")
        if self.default != "failed_and_unfinished":
            raise ConfigurationError("resume.default must be failed_and_unfinished")

    @classmethod
    def from_mapping(cls, value: object) -> ResumeSpec:
        data = expect_mapping(value, "resume", error_cls=ConfigurationError)
        return cls(data.get("enabled", True), data.get("default", "failed_and_unfinished"))


@dataclass(frozen=True, slots=True)
class FailureSpec:
    max_attempts_per_unit: int = 2
    continue_independent_work: bool = True

    def __post_init__(self) -> None:
        attempts = self.max_attempts_per_unit
        if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
            raise ConfigurationError("failure.max_attempts_per_unit must be a positive integer")
        if not isinstance(self.continue_independent_work, bool):
            raise ConfigurationError("failure.continue_independent_work must be a boolean")

    @classmethod
    def from_mapping(cls, value: object) -> FailureSpec:
        data = expect_mapping(value, "failure", error_cls=ConfigurationError)
        return cls(
            data.get("max_attempts_per_unit", 2), data.get("continue_independent_work", True)
        )


@dataclass(frozen=True, slots=True)
class DeclarativeJobSpec:
    name: str
    kind: str
    pool_path: Path | None
    state: StateSpec
    document_path: Path | None
    job: Mapping[str, Any]
    raw: Mapping[str, Any] = field(repr=False)
    resume: ResumeSpec = ResumeSpec()
    failure: FailureSpec = FailureSpec()
    compile_pool_config: PoolConfig | None = field(default=None, repr=False, compare=False)
    execution: ExecutionSpec = field(default_factory=ExecutionSpec)
    document_limits: DocumentLimits = field(
        default=DEFAULT_DOCUMENT_LIMITS, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "job", _freeze(self.job))
        object.__setattr__(self, "raw", _freeze(self.raw))
        if not isinstance(self.execution, ExecutionSpec):
            raise ConfigurationError("execution must be an ExecutionSpec")
        if not isinstance(self.document_limits, DocumentLimits):
            raise ConfigurationError("document_limits must be a DocumentLimits")


@dataclass(frozen=True, slots=True)
class CompletionJobSpec:
    pool_config: PoolConfig
    messages: Sequence[Message]
    parts: Sequence[Part]
    name: str = "completion"
    request_options: RequestOptions = field(default_factory=RequestOptions)
    splittable: bool = False
    execution: ExecutionSpec = field(default_factory=ExecutionSpec)
    reduction: ReductionOptions | None = None

    def __post_init__(self) -> None:
        if self.reduction is not None and not isinstance(self.reduction, ReductionOptions):
            raise ConfigurationError("reduction must be ReductionOptions or None")
        if not isinstance(self.request_options, RequestOptions):
            raise ConfigurationError("CompletionJobSpec.request_options must be RequestOptions")
        self.request_options.require_supported()
        if not isinstance(self.execution, ExecutionSpec):
            raise ConfigurationError("execution must be an ExecutionSpec")
        if not isinstance(self.splittable, bool):
            raise ConfigurationError("CompletionJobSpec.splittable must be a boolean")
        if not isinstance(self.pool_config, PoolConfig):
            raise ConfigurationError(
                "CompletionJobSpec.pool_config must be a typed PoolConfig "
                "(parse_pool_config / load_pool_config); an untyped or live pool "
                "cannot be captured for durable reconstruction"
            )
        if self.pool_config.kind not in {PoolKind.ONLINE, PoolKind.BATCH}:
            raise ConfigurationError(
                f"CompletionJobSpec.pool_config.kind must be online or batch, "
                f"got {self.pool_config.kind!r}"
            )

    def request(self) -> CompletionRequest:
        return self.request_options.apply(
            CompletionRequest(
                messages=tuple(self.messages),
                parts=tuple(self.parts),
                splittable=self.splittable,
                reduction=self.reduction,
            )
        )


def load_job_spec(
    path: str | Path,
    *,
    limits: SourceLimits = DEFAULT_SOURCE_LIMITS,
    document_limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
    env: Mapping[str, str] | None = None,
) -> DeclarativeJobSpec:
    from ._filesystem import SourceRoot

    try:
        source = Path(path).resolve(strict=True)
        text = SourceRoot(source.parent).text(source, limits=limits)
    except (OSError, RuntimeError, ValueError, InvalidSourceError) as exc:
        raise ConfigurationError(f"Could not load job config {path}: {exc}") from exc
    parser = parse_json if source.suffix.lower() == ".json" else parse_yaml
    loaded = parser(text, source=str(source), limits=document_limits)
    if not isinstance(loaded, Mapping):
        raise ConfigurationError(f"Job config {source} must be a mapping")
    interpolated = resolve_job_environment(
        dict(loaded),
        env=dict(os.environ if env is None else env),
        source=f"job config {source}",
        limits=document_limits,
    )
    if not isinstance(interpolated, Mapping):
        raise ConfigurationError(f"Job config {source} must be a mapping")
    spec = parse_job_spec(
        interpolated,
        base_path=source.parent,
        document_path=source,
    )
    return replace(spec, document_limits=document_limits)


def resolve_job_environment(
    value: Mapping[str, Any],
    *,
    env: Mapping[str, str],
    source: str,
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
) -> Mapping[str, Any]:
    from lmpool.documents import validate_document

    validate_document(value, source=source, limits=limits)

    def expand(authored: Mapping[str, Any], path: str) -> dict[str, Any]:
        remainder = dict(authored)
        job = authored.get("job")
        if isinstance(job, Mapping):
            remainder["job"] = {key: item for key, item in job.items() if key != "request"}
        nodes = remainder.pop("jobs", None)
        expanded = cast(
            dict[str, Any],
            interpolate_value(
                remainder, path, env=env, max_string_bytes=limits.max_expanded_string_bytes
            ),
        )
        if isinstance(job, Mapping) and "request" in job:
            expanded["job"]["request"] = resolve_request_options(
                job["request"], env=env, path=f"{path}.job.request", limits=limits
            ).to_config_dict()
        if isinstance(nodes, Mapping):
            expanded["jobs"] = {
                name: expand(node, f"{path}.jobs.{name}") if isinstance(node, Mapping) else node
                for name, node in nodes.items()
            }
        elif nodes is not None:
            expanded["jobs"] = nodes
        return expanded

    result = expand(value, source)
    validate_document(result, source=source, limits=limits)
    return result


def parse_job_spec(
    value: Mapping[str, Any],
    *,
    base_path: str | Path,
    document_path: Path | None = None,
    allow_missing_pool: bool = False,
) -> DeclarativeJobSpec:
    root = Path(os.path.abspath(base_path))
    document = dict(value)
    name = document.get("name")
    if not isinstance(name, str) or not name:
        raise ConfigurationError("name must be a non-empty string")
    kind_value = document.get("kind")
    if not isinstance(kind_value, str) or not kind_value.strip():
        raise ConfigurationError("kind must be a non-empty string")
    normalized_kind = kind_value.strip()
    try:
        kind: str = JobKind(normalized_kind)
    except ValueError:
        kind = normalized_kind
    pool_value = document.get("pool")
    pool_path = None
    resolved_pool = document.get("resolved_pool")
    pool_config = (
        None
        if resolved_pool is None
        else parse_pool_config(resolved_pool, source="resolved pool", interpolate_env=False)
    )
    if pool_value is not None:
        if isinstance(pool_value, Mapping) and pool_config is not None:
            if set(pool_value) != {"profile"} or not isinstance(pool_value["profile"], str):
                raise ConfigurationError("pool selector must contain exactly one profile")
        elif not isinstance(pool_value, str) or not pool_value:
            raise ConfigurationError("pool must be a non-empty path")
        else:
            pool_path = Path(os.path.abspath(root / pool_value))
    if (
        kind != JobKind.GRAPH
        and pool_path is None
        and pool_config is None
        and not allow_missing_pool
    ):
        raise ConfigurationError("pool is required")
    state_data = document.get("state", {})
    if not isinstance(state_data, Mapping):
        raise ConfigurationError("state must be a mapping")
    backend = state_data.get("backend", "sqlite")
    if backend != "sqlite":
        raise ConfigurationError("state.backend must be sqlite")
    state_path = state_data.get("path", DEFAULT_STATE_PATH)
    if not isinstance(state_path, str) or not state_path:
        raise ConfigurationError("state.path must be a non-empty path")
    job = document.get("job", {})
    if not isinstance(job, Mapping):
        raise ConfigurationError("job must be a mapping")
    resume = ResumeSpec.from_mapping(document.get("resume", {}))
    failure = FailureSpec.from_mapping(document.get("failure", {}))
    execution_data = document.get("execution", {})
    if not isinstance(execution_data, Mapping):
        raise ConfigurationError("execution must be a mapping")
    execution = ExecutionSpec(
        execution_data.get("stop_after_accepted"),
        execution_data.get("max_parallel_parts"),
        {
            key: item
            for key, item in execution_data.items()
            if key not in {"stop_after_accepted", "max_parallel_parts"}
        },
    )
    return DeclarativeJobSpec(
        name=name,
        kind=kind,
        pool_path=pool_path,
        state=StateSpec(backend="sqlite", path=Path(os.path.abspath(root / state_path))),
        document_path=document_path,
        job=job,
        resume=resume,
        failure=failure,
        raw=document,
        execution=execution,
        compile_pool_config=pool_config,
    )


def compile_completion(spec: DeclarativeJobSpec) -> CompletionRequest:
    data = spec.job
    if (
        any(
            name in data
            for name in (
                "max_output_tokens",
                "temperature",
                "reasoning_effort",
                "preferences",
                "output_token_expansion",
            )
        )
        or "preferences" in spec.raw
    ):
        raise ConfigurationError("completion request controls must use job.request")
    options = RequestOptions.from_mapping(data.get("request", {}), path="job.request")
    options.require_supported(path="job.request")
    messages_value = data.get("messages", ())
    if not isinstance(messages_value, Sequence) or isinstance(messages_value, (str, bytes)):
        raise ConfigurationError("job.messages must be a sequence")
    messages: list[Message] = []
    for index, value in enumerate(messages_value):
        if not isinstance(value, Mapping):
            raise ConfigurationError(f"job.messages[{index}] must be a mapping")
        value = cast(dict[str, Any], dict(value))
        role = value.get("role")
        content = value.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise ConfigurationError(
                f"job.messages[{index}] requires a valid role and string content"
            )
        messages.append(Message(role=role, content=content))
    splittable = job_splittable(data)
    parts = _load_parts(spec, data.get("parts", ()), splittable)
    schema = data.get("response_schema")
    response_format = None
    if schema is not None:
        schema_value = _load_schema(schema, spec)
        response_format = StructuredOutputSpec(name=f"{spec.name}_result", schema=schema_value)
    return options.apply(
        CompletionRequest(
            messages=messages,
            parts=parts,
            splittable=splittable,
            response_format=response_format,
            metadata={"job_name": spec.name, "job_kind": spec.kind},
            reduction=None
            if data.get("reduction") is None
            else ReductionOptions.from_mapping(data["reduction"]),
        )
    )


def _load_parts(
    spec: DeclarativeJobSpec, value: object, default_splittable: bool
) -> tuple[Part, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ConfigurationError("job.parts must be a sequence")
    root = spec.document_path.parent if spec.document_path else Path.cwd()
    result: list[Part] = []
    for index, entry in enumerate(value):
        start = len(result)
        if not isinstance(entry, Mapping):
            raise ConfigurationError(f"job.parts[{index}] must be a mapping")
        entry = cast(dict[str, Any], dict(entry))
        splittable = part_splittable(entry, index, default_splittable)
        metadata_value = entry.get("metadata", {})
        if not isinstance(metadata_value, Mapping):
            raise ConfigurationError(f"job.parts[{index}].metadata must be a mapping")
        metadata = dict(metadata_value)
        if entry.get("split") is not None:
            if "split" in metadata and metadata["split"] != entry["split"]:
                raise ConfigurationError(f"job.parts[{index}] declares conflicting split metadata")
            metadata["split"] = entry["split"]
        if "content" in entry:
            part_id = entry.get("id", f"inline-{index + 1}")
            result.append(
                Part(
                    id=part_id,
                    content=entry["content"],
                    splittable=splittable,
                    metadata=metadata,
                    reduction=None
                    if entry.get("reduction") is None
                    else ReductionOptions.from_mapping(entry["reduction"]),
                )
            )
        elif "path" in entry:
            path = root / str(entry["path"])
            result.append(
                load_file_part(
                    path,
                    part_id=str(entry.get("id", entry["path"])),
                    splittable=splittable,
                    metadata=metadata,
                    root=root,
                )
            )
        elif "folder" in entry:
            folder = root / str(entry["folder"])
            include = entry.get("include", "**/*.txt")
            for part in load_folder_parts(
                folder, include=include, splittable=splittable, metadata=metadata, root=root
            ):
                result.append(
                    Part(
                        id=str(Path(entry["folder"]) / part.id),
                        content=part.content,
                        splittable=part.splittable,
                        metadata=part.metadata,
                    )
                )
        elif "zip" in entry:
            archive = root / str(entry["zip"])
            include = entry.get("include", "**/*.txt")
            for part in load_zip_parts(
                archive,
                include=include,
                splittable=splittable,
                metadata=metadata,
                root=root,
            ):
                result.append(
                    Part(
                        id=str(Path(entry["zip"]) / part.id),
                        content=part.content,
                        splittable=part.splittable,
                        metadata=part.metadata,
                    )
                )
        else:
            raise ConfigurationError(f"job.parts[{index}] requires content, path, folder, or zip")
        if entry.get("reduction") is not None:
            options = ReductionOptions.from_mapping(entry["reduction"])
            result[start:] = [replace(part, reduction=options) for part in result[start:]]
    return tuple(result)


def _load_schema(value: object, spec: DeclarativeJobSpec) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return cast(dict[str, Any], dict(value))
    if not isinstance(value, str):
        raise ConfigurationError("job.response_schema must be a mapping or path")
    root = spec.document_path.parent if spec.document_path else Path.cwd()
    return JobSourceResolver(root).json_mapping(value, target="job.response_schema")


def _freeze(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return freeze_mapping(value, "job configuration", error_cls=ConfigurationError)


__all__ = [
    "DEFAULT_STATE_PATH",
    "CompletionJobSpec",
    "DeclarativeJobSpec",
    "FailureSpec",
    "JobKind",
    "ResumeSpec",
    "StateSpec",
    "compile_completion",
    "load_job_spec",
    "parse_job_spec",
]
