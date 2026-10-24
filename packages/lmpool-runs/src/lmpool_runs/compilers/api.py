
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Protocol, cast

from lmpool.config import PoolKind, load_pool_config
from lmpool.configuration_descriptors import ConfigurationDescriptor
from lmpool.errors import ConfigurationError
from lmpool.request import CompletionRequest, Part
from lmpool.request_options import request_options_schema

from lmpool_runs.ballots import BallotRecord
from lmpool_runs.declarative import DeclarativeJobSpec
from lmpool_runs.envelope import CompilerIdentity
from lmpool_runs.errors import RestorationUnavailableError
from lmpool_runs.resolution import JobSourceResolver
from lmpool_runs.stopping import AcceptedResultTarget

AcceptanceValidator = Callable[[str | None, str], str | None]
BallotExtractor = Callable[[str, str, tuple[str, ...]], Sequence[BallotRecord]]


@dataclass(frozen=True, slots=True)
class MaterializedPart:
    part: Part
    validator: AcceptanceValidator | None = None
    ballot_extractor: BallotExtractor | None = None
    local_output: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.part, Part):
            raise ConfigurationError("materialized part must contain a Part")
        if self.local_output is not None and not isinstance(self.local_output, str):
            raise ConfigurationError("materialized local_output must be a string")


DependencyMaterializer = Callable[[Part, Mapping[str, str | None], Any], Part | MaterializedPart]
GraphInputMaterializer = Callable[[Mapping[str, Any]], Mapping[str, Any]]


@dataclass(frozen=True, slots=True)
class JobKindDescriptor:
    kind: str
    title: str
    description: str
    config_schema: Mapping[str, Any]
    input_ports: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    output_ports: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    ui_hints: Mapping[str, Any] = field(default_factory=dict)
    projections: tuple[str, ...] = ("progress", "result")
    weighted_progress: str = "parts"
    capabilities: tuple[str, ...] = ()
    request_fields: tuple[str, ...] = ()
    configuration_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("kind", "title", "description", "weighted_progress"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"Job kind descriptor {name} must be a non-empty string")
            if value != value.strip():
                raise ConfigurationError(
                    f"Job kind descriptor {name} must not have surrounding whitespace"
                )
        for name in ("projections", "capabilities", "request_fields", "configuration_fields"):
            values = getattr(self, name)
            if any(not isinstance(item, str) or not item.strip() for item in values):
                raise ConfigurationError(
                    f"Job kind descriptor {name} must contain non-empty strings"
                )
            if len(set(values)) != len(values):
                raise ConfigurationError(f"Job kind descriptor {name} must not contain duplicates")
            object.__setattr__(self, name, tuple(values))
        request_options_schema(supported_fields=self.request_fields)
        object.__setattr__(self, "config_schema", _freeze_descriptor_mapping(self.config_schema))
        job_properties = (
            self.config_schema.get("properties", {}).get("job", {}).get("properties", {})
        )
        if set(self.configuration_fields) - job_properties.keys():
            raise ConfigurationError("configuration_fields must name owned job schema properties")
        object.__setattr__(self, "input_ports", _freeze_port_schemas(self.input_ports))
        object.__setattr__(self, "output_ports", _freeze_port_schemas(self.output_ports))
        object.__setattr__(self, "ui_hints", _freeze_descriptor_mapping(self.ui_hints))


@dataclass(frozen=True, slots=True)
class CompiledJob:
    request: CompletionRequest
    validator: AcceptanceValidator | None = None
    validator_id: str | None = None
    dependencies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    dependency_inputs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    dependency_minimums: Mapping[str, int] = field(default_factory=dict)
    dependency_materializer: DependencyMaterializer | None = None
    dependency_materializer_id: str | None = None
    ballot_extractor: BallotExtractor | None = None
    ballot_extractor_id: str | None = None
    input_schemas: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    output_schema: Mapping[str, Any] | None = None
    max_parallel_parts: int | None = None
    semantic_identity: Mapping[str, Any] | None = None
    local_outputs: Mapping[str, str] = field(default_factory=dict)
    acceptance_target: AcceptedResultTarget | None = None
    graph_input_materializer: GraphInputMaterializer | None = None
    graph_input_materializer_id: str | None = None
    graph_node_jobs: Mapping[str, CompiledJob] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.graph_input_materializer is None) != (self.graph_input_materializer_id is None):
            raise ConfigurationError("graph input materializer requires an explicit identity")
        object.__setattr__(self, "graph_node_jobs", MappingProxyType(dict(self.graph_node_jobs)))
        parts = {part.id for part in self.request.parts}
        if any(
            part_id not in parts or not isinstance(output, str)
            for part_id, output in self.local_outputs.items()
        ):
            raise ConfigurationError("local_outputs must map declared part ids to strings")
        object.__setattr__(self, "local_outputs", MappingProxyType(dict(self.local_outputs)))
        if any(self.dependencies.get(part_id) for part_id in self.local_outputs):
            raise ConfigurationError("local_outputs cannot depend on other parts")
        if self.acceptance_target is not None:
            if not isinstance(self.acceptance_target, AcceptedResultTarget):
                raise ConfigurationError("acceptance_target must be an AcceptedResultTarget")
            eligible = (parts or {"result"}) - self.local_outputs.keys()
            if not set(self.acceptance_target.part_ids).issubset(eligible):
                raise ConfigurationError("acceptance target must reference eligible declared parts")
            if (
                self.dependencies
                or self.dependency_materializer is not None
                or self.request.splittable
                or any(part.splittable for part in self.request.parts)
            ):
                raise ConfigurationError("accepted targets require independent unsplittable parts")

    def provider_request(self) -> CompletionRequest | None:
        if not self.local_outputs:
            return self.request
        parts = tuple(part for part in self.request.parts if part.id not in self.local_outputs)
        return replace(self.request, parts=parts) if parts else None


class RegisterableCompiler(Protocol):
    kind: str

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob: ...

    def project_progress(self, progress: object) -> object: ...

    def project_result(self, result: object) -> object: ...


class JobCompiler(RegisterableCompiler, Protocol):
    identity: CompilerIdentity

    def resolve_document(
        self, spec: DeclarativeJobSpec, resolver: JobSourceResolver
    ) -> Mapping[str, Any]: ...

    def resolve_job(
        self,
        job: Mapping[str, Any],
        *,
        spec: DeclarativeJobSpec,
        resolver: JobSourceResolver,
    ) -> Mapping[str, Any]: ...


class IdentityJobProjections:
    def project_progress(self, progress: object) -> object:
        return progress

    def project_result(self, result: object) -> object:
        return result


class InlineDocumentResolution:
    kind: str

    def resolve_job(
        self,
        job: Mapping[str, Any],
        *,
        spec: DeclarativeJobSpec,
        resolver: JobSourceResolver,
    ) -> Mapping[str, Any]:
        raise NotImplementedError("Job compilers must implement resolve_job")

    def resolve_document(
        self, spec: DeclarativeJobSpec, resolver: JobSourceResolver
    ) -> Mapping[str, Any]:
        document = dict(spec.raw)
        if spec.pool_path is not None:
            document["pool"] = str(spec.pool_path)
        state = dict(document.get("state") or {})
        state["backend"] = "sqlite"
        state["path"] = str(spec.state.path)
        document["state"] = state
        document["job"] = self.resolve_job(spec.job, spec=spec, resolver=resolver)
        return document


class CompilerRegistry:
    def __init__(self, compilers: Sequence[RegisterableCompiler] = ()) -> None:
        self._compilers: dict[str, RegisterableCompiler] = {}
        self._configuration: dict[str, ConfigurationDescriptor[Any]] = {}
        for compiler in compilers:
            self.register(compiler)

    def register(self, compiler: RegisterableCompiler) -> None:
        if not isinstance(compiler.kind, str) or not compiler.kind.strip():
            raise ConfigurationError("Compiler kind must be a non-empty string")
        if compiler.kind != compiler.kind.strip():
            raise ConfigurationError("Compiler kind must not have surrounding whitespace")
        if not callable(getattr(compiler, "project_progress", None)) or not callable(
            getattr(compiler, "project_result", None)
        ):
            raise ConfigurationError(
                f"Compiler {compiler.kind!r} must define project_progress and project_result"
            )
        if compiler.kind in self._compilers:
            raise ConfigurationError(f"Duplicate compiler for job kind {compiler.kind}")
        self._compilers[compiler.kind] = compiler
        bind = getattr(compiler, "bind_registry", None)
        if callable(bind):
            bind(self)
        contributions = getattr(compiler, "configuration_descriptors", ())
        for descriptor in contributions:
            self.register_configuration(descriptor)

    def register_configuration(self, descriptor: ConfigurationDescriptor[Any]) -> None:
        if not isinstance(descriptor, ConfigurationDescriptor):
            raise ConfigurationError("helper settings require a ConfigurationDescriptor")
        for name in self._configuration:
            if (
                name == descriptor.name
                or name.startswith(descriptor.name + ".")
                or descriptor.name.startswith(name + ".")
            ):
                raise ConfigurationError(
                    f"Duplicate or overlapping helper configuration: {descriptor.name}"
                )
        self._configuration[descriptor.name] = descriptor

    def configuration_descriptors(self) -> tuple[ConfigurationDescriptor[Any], ...]:
        return tuple(self._configuration[name] for name in sorted(self._configuration))

    def configuration_descriptor(self, name: str) -> ConfigurationDescriptor[Any]:
        descriptor = self._configuration.get(name)
        if descriptor is None:
            raise ConfigurationError(f"No configuration owner registered for helpers.{name}")
        return descriptor

    def compiler(self, kind: str) -> RegisterableCompiler:
        compiler = self._compilers.get(kind)
        if compiler is None:
            raise ConfigurationError(f"No compiler registered for job kind {kind}")
        return compiler

    def descriptor(self, kind: str) -> JobKindDescriptor:
        compiler = self.compiler(kind)
        provided = getattr(compiler, "descriptor", None)
        descriptor = provided() if callable(provided) else provided
        if descriptor is None:
            return _generic_descriptor(kind)
        if not isinstance(descriptor, JobKindDescriptor):
            raise ConfigurationError(f"Compiler {kind!r} descriptor must be a JobKindDescriptor")
        if descriptor.kind != kind:
            raise ConfigurationError(
                f"Compiler {kind!r} descriptor declares mismatched kind {descriptor.kind!r}"
            )
        return descriptor

    def descriptors(self) -> tuple[JobKindDescriptor, ...]:
        return tuple(self.descriptor(kind) for kind in self._compilers)

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob:
        compiled = self.compiler(spec.kind).compile(spec)
        execution = spec.execution
        parallel = execution.max_parallel_parts
        if parallel is not None:
            parallel = (
                parallel
                if compiled.max_parallel_parts is None
                else min(parallel, compiled.max_parallel_parts)
            )
            compiled = replace(compiled, max_parallel_parts=parallel)
        if execution.stop_after_accepted is None:
            return compiled
        config = spec.compile_pool_config
        if config is None and spec.pool_path is not None:
            config = load_pool_config(spec.pool_path, limits=spec.document_limits)
        if config is None or config.kind is not PoolKind.ONLINE:
            raise ConfigurationError("stop_after_accepted requires a standalone online pool")
        eligible = (
            tuple(
                part.id for part in compiled.request.parts if part.id not in compiled.local_outputs
            )
            if compiled.request.parts
            else ("result",)
        )
        return replace(
            compiled,
            acceptance_target=AcceptedResultTarget(execution.stop_after_accepted, eligible),
        )

    def compile_graph_node(
        self, spec: DeclarativeJobSpec, inputs: Mapping[str, CompiledJob]
    ) -> CompiledJob:
        compiler = self.compiler(spec.kind)
        hook = getattr(compiler, "compile_graph_node", None)
        result = hook(spec, inputs) if callable(hook) else self.compile(spec)
        if not isinstance(result, CompiledJob):
            raise ConfigurationError("graph node compiler must return a CompiledJob")
        return result

    def restoration_identity(self, kind: str) -> CompilerIdentity:
        identity = getattr(self.compiler(kind), "identity", None)
        if identity is None:
            raise RestorationUnavailableError(
                f"Compiler for job kind {kind!r} does not declare a restoration identity; "
                "durable submission is not supported for this job kind"
            )
        return identity

    def resolve_document(
        self, spec: DeclarativeJobSpec, resolver: JobSourceResolver
    ) -> Mapping[str, Any]:
        self.restoration_identity(spec.kind)
        compiler = cast(JobCompiler, self.compiler(spec.kind))
        return compiler.resolve_document(spec, resolver)

    def compiler_for_restoration(self, kind: str, identity: CompilerIdentity) -> JobCompiler:
        compiler = self._compilers.get(kind)
        if compiler is None:
            raise RestorationUnavailableError(
                f"No compiler registered for job kind {kind!r}; "
                "the run cannot be reconstructed in this installation"
            )
        installed = getattr(compiler, "identity", None)
        if installed is None:
            raise RestorationUnavailableError(
                f"The installed compiler for job kind {kind!r} does not support durable "
                "restoration; the run cannot be reconstructed"
            )
        if installed != identity:
            raise RestorationUnavailableError(
                f"The run was compiled by {identity.name}@{identity.contract_version}, but the "
                f"installed compiler for kind {kind!r} is "
                f"{installed.name}@{installed.contract_version}; the run cannot be reconstructed"
            )
        return cast(JobCompiler, compiler)

    def assert_restorable(self, spec: DeclarativeJobSpec) -> None:
        checker = getattr(self.compiler(spec.kind), "assert_restorable", None)
        if callable(checker):
            checker(spec)

    def project_progress(self, kind: str, progress: object) -> object:
        return self.compiler(kind).project_progress(progress)

    def project_result(
        self,
        kind: str,
        result: object,
        *,
        compiled: CompiledJob | None = None,
        part: str | None = None,
    ) -> object:
        compiler = self.compiler(kind)
        selected = getattr(compiler, "project_compiled_part_result", None)
        if compiled is not None and part is not None and callable(selected):
            return selected(compiled, result, part)
        contextual = getattr(compiler, "project_compiled_result", None)
        if compiled is not None and callable(contextual):
            return contextual(compiled, result)
        return compiler.project_result(result)


def _freeze_descriptor_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError("Job kind descriptor mappings must be mappings")
    return MappingProxyType(
        {str(key): _freeze_descriptor_value(item) for key, item in value.items()}
    )


def _freeze_descriptor_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _freeze_descriptor_mapping(cast(Mapping[str, Any], value))
    if isinstance(value, list | tuple):
        return tuple(_freeze_descriptor_value(item) for item in value)
    return value


def _freeze_port_schemas(
    value: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        raise ConfigurationError("Job kind descriptor ports must be a mapping")
    ports: dict[str, Mapping[str, Any]] = {}
    for name, schema in value.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ConfigurationError("Job kind descriptor port names must be non-empty strings")
        if not isinstance(schema, Mapping):
            raise ConfigurationError(f"Job kind descriptor port {name!r} must have a schema")
        ports[name] = _freeze_descriptor_mapping(schema)
    return MappingProxyType(ports)


def _job_config_schema(
    kind: str,
    *,
    job_schema: Mapping[str, Any] | None = None,
    graph: bool = False,
) -> Mapping[str, Any]:
    from lmpool_runs.job_schema import pool_selector_schema

    properties: dict[str, Any] = {
        "name": {"type": "string", "minLength": 1},
        "kind": {"const": kind},
        "state": {
            "type": "object",
            "properties": {
                "backend": {"const": "sqlite"},
                "path": {"type": "string", "minLength": 1},
            },
            "additionalProperties": True,
        },
    }
    required = ["name", "kind"]
    if graph:
        properties["job"] = dict(job_schema or {"type": "object"})
        properties["jobs"] = {
            "type": "object",
            "minProperties": 1,
            "additionalProperties": {
                "type": "object",
                "required": ["kind", "pool", "job"],
                "additionalProperties": True,
            },
        }
        required.append("jobs")
    else:
        properties["pool"] = pool_selector_schema()
        properties["job"] = dict(job_schema or {"type": "object"})
        required.extend(("pool", "job"))
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"lmpool {kind} job",
        "type": "object",
        "required": required,
        "properties": properties,
        "additionalProperties": True,
    }


_PROJECTION_CAPABILITIES = (
    "progress_projection",
    "result_projection",
    "weighted_progress",
)


def _generic_descriptor(kind: str) -> JobKindDescriptor:
    title = kind.replace("-", " ").replace("_", " ").title()
    return JobKindDescriptor(
        kind=kind,
        title=title,
        description=f"Registered {title} job compiler.",
        config_schema=_job_config_schema(
            kind,
            job_schema={"type": "object", "additionalProperties": True},
        ),
        input_ports={"input": {}},
        output_ports={"result": {}},
        ui_hints={"editor": "raw", "icon": "plug", "category": "plugin"},
        weighted_progress="parts",
        capabilities=_PROJECTION_CAPABILITIES,
    )


__all__ = [
    "AcceptanceValidator",
    "BallotExtractor",
    "CompiledJob",
    "CompilerRegistry",
    "IdentityJobProjections",
    "InlineDocumentResolution",
    "JobCompiler",
    "JobKindDescriptor",
    "RegisterableCompiler",
]
