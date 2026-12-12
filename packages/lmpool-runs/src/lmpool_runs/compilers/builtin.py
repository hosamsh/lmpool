from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from lmpool.config import PoolConfig, load_pool_config
from lmpool.errors import ConfigurationError
from lmpool.reduction import ReductionOptions
from lmpool.request import CompletionRequest, Part
from lmpool.request_options import RequestOptions, request_options_schema
from lmpool.serialization import json_value
from lmpool.structured import StructuredOutputSpec

from lmpool_runs._composition import validate_pool_options
from lmpool_runs._semantics import _compiled_semantics, _jsonable
from lmpool_runs._shared import _graph_node_spec
from lmpool_runs.ballots import (
    BALLOT_ORDER_SINGLE,
    BALLOT_RECORDED,
    BallotRecord,
)
from lmpool_runs.compilers.api import (
    _PROJECTION_CAPABILITIES,
    BallotExtractor,
    CompiledJob,
    CompilerRegistry,
    IdentityJobProjections,
    InlineDocumentResolution,
    JobCompiler,
    JobKindDescriptor,
    RegisterableCompiler,
    _job_config_schema,
)
from lmpool_runs.declarative import (
    DeclarativeJobSpec,
    JobKind,
    compile_completion,
)
from lmpool_runs.envelope import CompilerIdentity
from lmpool_runs.errors import RestorationUnavailableError
from lmpool_runs.resolution import JobSourceResolver, job_splittable, resolve_parts_entries
from lmpool_runs.views import RunResult

_COMPLETION_DESCRIPTOR = JobKindDescriptor(
    kind=JobKind.COMPLETION,
    title="Completion",
    description="Run one or more prompt parts through an LMPool.",
    request_fields=(
        "max_output_tokens",
        "temperature",
        "reasoning_effort",
        "preferences",
        "output_token_expansion",
    ),
    configuration_fields=("reduction",),
    config_schema=_job_config_schema(
        JobKind.COMPLETION,
        job_schema={
            "type": "object",
            "properties": {
                "messages": {"type": "array", "items": {"type": "object"}},
                "parts": {"type": "array", "items": {"type": "object"}},
                "request": request_options_schema(),
                "reduction": ReductionOptions.schema(),
                "max_output_tokens": False,
                "temperature": False,
                "reasoning_effort": False,
                "output_token_expansion": False,
                "preferences": False,
                "splittable": {"type": "boolean"},
                "response_schema": {"type": ["object", "string"]},
            },
            "additionalProperties": True,
        },
    ),
    input_ports={
        "messages": {"type": "array", "items": {"type": "object"}},
        "parts": {"type": "array", "items": {"type": "object"}},
    },
    output_ports={"completion": {}},
    ui_hints={"editor": "completion", "icon": "message-square", "category": "generation"},
    weighted_progress="parts",
    capabilities=(*_PROJECTION_CAPABILITIES, "structured_output", "artifact_inputs"),
)

_PANEL_DESCRIPTOR = JobKindDescriptor(
    kind=JobKind.PANEL,
    title="Panel",
    description="Run independent judges and an optional consolidation stage.",
    request_fields=(
        "max_output_tokens",
        "temperature",
        "reasoning_effort",
        "preferences",
        "output_token_expansion",
    ),
    config_schema=_job_config_schema(
        JobKind.PANEL,
        job_schema={
            "type": "object",
            "required": ["task", "judges"],
            "properties": {
                "task": {"type": "string", "minLength": 1},
                "request": request_options_schema(),
                "input": {"type": ["string", "object"]},
                "judges": {"type": "array", "minItems": 1, "items": {"type": "object"}},
                "consolidation": {"type": "object"},
            },
            "additionalProperties": True,
        },
    ),
    input_ports={"input": {}, "judge_requirements": {"type": "object"}},
    output_ports={
        "judges": {"type": "array", "items": {"type": "object"}},
        "consolidated": {},
    },
    ui_hints={"editor": "panel", "icon": "users", "category": "judgement"},
    weighted_progress="stages",
    projections=("progress", "result", "ballots"),
    capabilities=(*_PROJECTION_CAPABILITIES, "dependencies", "fan_in", "ballot_projection"),
)

_GRAPH_DESCRIPTOR = JobKindDescriptor(
    kind=JobKind.GRAPH,
    title="Graph",
    description="Compose registered job kinds into a durable dependency graph.",
    request_fields=(
        "max_output_tokens",
        "temperature",
        "reasoning_effort",
        "preferences",
        "output_token_expansion",
    ),
    config_schema=_job_config_schema(
        JobKind.GRAPH,
        graph=True,
        job_schema={
            "type": "object",
            "properties": {"request": request_options_schema()},
            "additionalProperties": True,
        },
    ),
    input_ports={"nodes": {"type": "object"}, "bindings": {"type": "object"}},
    output_ports={"nodes": {"type": "object"}},
    ui_hints={"editor": "graph", "icon": "workflow", "category": "composition"},
    weighted_progress="nodes",
    capabilities=(
        *_PROJECTION_CAPABILITIES,
        "dependencies",
        "parallel_branches",
        "typed_bindings",
    ),
)


class CompletionCompiler(IdentityJobProjections, InlineDocumentResolution):
    kind: str = JobKind.COMPLETION
    identity = CompilerIdentity(name="lmpool.completion", contract_version=3)

    def descriptor(self) -> JobKindDescriptor:
        return _COMPLETION_DESCRIPTOR

    def validate_defaults(self, job: Mapping[str, Any]) -> None:
        if "reduction" in job and job["reduction"] is not None:
            ReductionOptions.from_mapping(job["reduction"])

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob:
        request = compile_completion(spec)
        return CompiledJob(
            request=request,
            output_schema=request.response_format.schema
            if isinstance(request.response_format, StructuredOutputSpec)
            else None,
        )

    def resolve_job(
        self,
        job: Mapping[str, Any],
        *,
        spec: DeclarativeJobSpec,
        resolver: JobSourceResolver,
    ) -> Mapping[str, Any]:
        resolved = dict(job)
        if "parts" in resolved:
            resolved["parts"] = resolve_parts_entries(
                resolved["parts"],
                resolver=resolver,
                default_splittable=job_splittable(resolved),
            )
        schema = resolved.get("response_schema")
        if isinstance(schema, str):
            resolved["response_schema"] = resolver.json_mapping(
                schema, target="job.response_schema"
            )
        return resolved


_PANEL_SUBJECT = "input"

_PANEL_BALLOT_KIND = "panel.rater"


def _rater_ballot_extractor(rater_ids: tuple[str, ...]) -> BallotExtractor:
    raters = frozenset(rater_ids)

    def extract(
        part_id: str, output: str, model_names: tuple[str, ...]
    ) -> tuple[BallotRecord, ...]:
        if part_id not in raters:
            return ()
        return (
            BallotRecord(
                ballot_id=part_id,
                part_id=part_id,
                judge_id=part_id,
                candidate_a=_PANEL_SUBJECT,
                presentation_order=BALLOT_ORDER_SINGLE,
                origin_model=model_names[0] if model_names else None,
                status=BALLOT_RECORDED,
                label=output,
                payload={"kind": _PANEL_BALLOT_KIND},
            ),
        )

    return extract


class PanelCompiler(IdentityJobProjections, InlineDocumentResolution):
    kind: str = JobKind.PANEL
    identity = CompilerIdentity(name="lmpool.panel", contract_version=2)

    def descriptor(self) -> JobKindDescriptor:
        return _PANEL_DESCRIPTOR

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob:
        job = spec.job
        task = job.get("task")
        if not isinstance(task, str) or not task:
            raise ConfigurationError("job.task must be a non-empty string")
        input_text = _panel_input(job.get("input"), spec)
        judges_value = job.get("judges")
        if not isinstance(judges_value, Sequence) or isinstance(judges_value, (str, bytes)):
            raise ConfigurationError("job.judges must be a sequence")
        judges: dict[str, dict[str, Any]] = {}
        for index, value in enumerate(judges_value):
            if not isinstance(value, Mapping):
                raise ConfigurationError(f"job.judges[{index}] must be a mapping")
            judge = cast(dict[str, Any], dict(value))
            judge_id = judge.get("id")
            role = judge.get("role")
            if not isinstance(judge_id, str) or not judge_id:
                raise ConfigurationError(f"job.judges[{index}].id must be a non-empty string")
            if judge_id in judges:
                raise ConfigurationError(f"duplicate judge id: {judge_id}")
            if not isinstance(role, str) or not role:
                raise ConfigurationError(f"job.judges[{index}].role must be a non-empty string")
            if not isinstance(judge.get("requirements", {}), Mapping):
                raise ConfigurationError(f"job.judges[{index}].requirements must be a mapping")
            if not isinstance(judge.get("preferences", {}), Mapping):
                raise ConfigurationError(f"job.judges[{index}].preferences must be a mapping")
            judges[judge_id] = judge
        consolidation = job.get("consolidation", {})
        if not isinstance(consolidation, Mapping):
            raise ConfigurationError("job.consolidation must be a mapping")
        consolidation_data = cast(dict[str, Any], dict(consolidation))
        enabled = consolidation_data.get("enabled", True)
        if type(enabled) is not bool:
            raise ConfigurationError("job.consolidation.enabled must be a boolean")
        consolidator = consolidation_data.get("judge") if enabled else None
        if consolidator is not None and consolidator not in judges:
            raise ConfigurationError("job.consolidation.judge must reference a declared judge")
        rater_ids = tuple(judge_id for judge_id in judges if judge_id != consolidator)
        minimum = consolidation_data.get("minimum_successful_raters", len(rater_ids))
        if type(minimum) is not int or minimum < 1 or minimum > len(rater_ids):
            raise ConfigurationError(
                "job.consolidation.minimum_successful_raters must fit the rater count"
            )
        parts: list[Part] = []
        dependencies: dict[str, tuple[str, ...]] = {}
        for judge_id, judge in judges.items():
            needs = rater_ids if judge_id == consolidator else ()
            dependencies[judge_id] = needs
            parts.append(
                Part(
                    id=judge_id,
                    content=json.dumps(
                        {
                            "task": task,
                            "input": input_text,
                            "judge": {
                                "id": judge_id,
                                "role": judge["role"],
                                "instructions": judge.get("instructions", ""),
                            },
                            "needs": needs,
                            "minimum_successful_raters": minimum,
                        },
                        sort_keys=True,
                    ),
                    splittable=False,
                    metadata={
                        "judge_id": judge_id,
                        "needs": needs,
                        "requirements": dict(judge.get("requirements", {})),
                        "preferences": dict(judge.get("preferences", {})),
                    },
                )
            )
        request = CompletionRequest(
            messages=(),
            parts=tuple(parts),
            splittable=False,
            metadata={"job_name": spec.name, "job_kind": JobKind.PANEL.value},
        )
        minimums = {str(consolidator): minimum} if consolidator is not None else {}
        return CompiledJob(
            request=RequestOptions.from_mapping(job.get("request", {}), path="job.request").apply(
                request
            ),
            dependencies=dependencies,
            dependency_minimums=minimums,
            ballot_extractor=_rater_ballot_extractor(rater_ids),
            ballot_extractor_id="lmpool.panel.ballots:1",
        )

    def compile_graph_node(
        self, spec: DeclarativeJobSpec, inputs: Mapping[str, CompiledJob]
    ) -> CompiledJob:
        if "input" not in inputs:
            return self.compile(spec)
        base_job = dict(spec.job)
        provisional = (
            base_job
            if base_job.get("input") is not None
            else {**base_job, "input": {"content": "Pending accepted upstream input"}}
        )
        template = self.compile(replace(spec, job=provisional))

        def materialize(values: Mapping[str, Any]) -> Mapping[str, Any]:
            if "input" not in values:
                raise ConfigurationError("panel graph node requires an upstream 'input' binding")
            raw_input = _decode_nested_json_payload(values["input"])
            content = (
                raw_input
                if isinstance(raw_input, str)
                else json.dumps(raw_input, sort_keys=True, ensure_ascii=False)
            )
            return {**base_job, "input": {"content": content}}

        return replace(
            template,
            input_schemas={"input": {}},
            graph_input_materializer=materialize,
            graph_input_materializer_id="lmpool.panel.input:1",
        )

    def resolve_job(
        self,
        job: Mapping[str, Any],
        *,
        spec: DeclarativeJobSpec,
        resolver: JobSourceResolver,
    ) -> Mapping[str, Any]:
        resolved = dict(job)
        input_value = resolved.get("input")
        if isinstance(input_value, Mapping) and "content" not in input_value:
            path_value = input_value.get("path")
            if not isinstance(path_value, str) or not path_value:
                raise ConfigurationError("job.input.path must be a non-empty path")
            resolved["input"] = {
                "content": resolver.text(path_value, target="job.input"),
            }
        return resolved

    def project_result(self, result: object) -> object:
        items = getattr(result, "items", None)
        if not isinstance(items, Mapping):
            return result
        return {
            "judges": tuple(
                {"judge_id": judge_id, "output": output} for judge_id, output in items.items()
            ),
            "failures": getattr(result, "failures", ()),
        }


class GraphCompiler(IdentityJobProjections):
    kind: str = JobKind.GRAPH
    identity = CompilerIdentity(name="lmpool.graph", contract_version=3)

    def __init__(self) -> None:
        self._registry: CompilerRegistry | None = None

    def descriptor(self) -> JobKindDescriptor:
        return _GRAPH_DESCRIPTOR

    def bind_registry(self, registry: CompilerRegistry) -> None:
        self._registry = registry

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob:
        jobs_value = spec.raw.get("jobs")
        if not isinstance(jobs_value, Mapping) or not jobs_value:
            raise ConfigurationError("graph jobs must define a non-empty jobs mapping")
        jobs = cast(dict[str, Any], dict(jobs_value))
        dependencies: dict[str, tuple[str, ...]] = {}
        parts: list[Part] = []
        for node_id, value in jobs.items():
            if not isinstance(node_id, str) or not node_id:
                raise ConfigurationError("graph node ids must be non-empty strings")
            if not isinstance(value, Mapping):
                raise ConfigurationError(f"jobs.{node_id} must be a mapping")
            node = cast(dict[str, Any], dict(value))
            node_kind_value = node.get("kind")
            if not isinstance(node_kind_value, str) or not node_kind_value.strip():
                raise ConfigurationError(f"jobs.{node_id}.kind must be a non-empty string")
            node_kind = node_kind_value.strip()
            if node_kind == JobKind.GRAPH:
                raise ConfigurationError("nested graph nodes are not supported")
            if not node.get("resolved_pool") and (
                not isinstance(node.get("pool"), str) or not node["pool"]
            ):
                raise ConfigurationError(f"jobs.{node_id}.pool must be a non-empty path")
            if not isinstance(node.get("job", {}), Mapping):
                raise ConfigurationError(f"jobs.{node_id}.job must be a mapping")
            needs_value = node.get("needs", ())
            if not isinstance(needs_value, Sequence) or isinstance(needs_value, (str, bytes)):
                raise ConfigurationError(f"jobs.{node_id}.needs must be a sequence")
            needs = tuple(str(item) for item in needs_value)
            dependencies[node_id] = needs
            parts.append(
                Part(
                    id=node_id,
                    content=json.dumps(json_value(node), sort_keys=True),
                    splittable=False,
                    metadata={"graph_node": node_id, "needs": needs},
                )
            )
        _validate_graph(dependencies)
        root = spec.document_path.parent if spec.document_path else Path.cwd()
        compiled_nodes: dict[str, CompiledJob] = {}
        output_schemas: dict[str, Mapping[str, Any] | None] = {}
        loaded_pools: dict[Path, PoolConfig] = {}

        def compile_node(node_id: str) -> None:
            if node_id in compiled_nodes:
                return
            for dependency in dependencies[node_id]:
                compile_node(dependency)
            value = jobs[node_id]
            node_spec = _compiled_graph_node_spec(
                spec, node_id, cast(Mapping[str, Any], value), root
            )
            if node_spec.pool_path is None and node_spec.compile_pool_config is None:
                raise ConfigurationError(f"jobs.{node_id}.pool is required")
            if node_spec.compile_pool_config is None:
                assert node_spec.pool_path is not None
                resolved_pool_path = node_spec.pool_path.resolve()
                pool_cfg = loaded_pools.get(resolved_pool_path)
                if pool_cfg is None:
                    pool_cfg = load_pool_config(
                        node_spec.pool_path, limits=node_spec.document_limits
                    )
                    validate_pool_options(pool_cfg)
                    loaded_pools[resolved_pool_path] = pool_cfg
                node_spec = replace(node_spec, compile_pool_config=pool_cfg)
            compiler = self._compiler_for_node(node_spec.kind)
            descriptor = self._registry.descriptor(node_spec.kind) if self._registry else None
            if descriptor is not None and "standalone_only" in descriptor.capabilities:
                raise ConfigurationError(
                    f"job kind {node_spec.kind!r} supports standalone jobs only"
                )
            graph_job = descriptor is not None and "graph_job" in descriptor.capabilities
            bindings = cast(Mapping[str, Any], value).get("inputs", {})
            inputs = (
                {
                    str(name): compiled_nodes[str(binding["from"]).split(".", 1)[0]]
                    for name, binding in bindings.items()
                    if isinstance(binding, Mapping)
                    and isinstance(binding.get("from"), str)
                    and str(binding["from"]).split(".", 1)[0] in dependencies[node_id]
                }
                if isinstance(bindings, Mapping)
                else {}
            )
            if graph_job or (inputs and callable(getattr(compiler, "compile_graph_node", None))):
                if self._registry is None:
                    raise RuntimeError("GraphCompiler must be registered")
                compiled_nodes[node_id] = self._registry.compile_graph_node(node_spec, inputs)
            else:
                compiled_nodes[node_id] = compiler.compile(node_spec)
            compiled = compiled_nodes[node_id]
            schema = compiled.output_schema
            output_schemas[node_id] = (
                {
                    "type": "object",
                    "properties": {
                        part.id: {
                            "type": "string",
                            "contentMediaType": "application/json",
                            "contentSchema": schema,
                        }
                        for part in compiled.request.parts
                    },
                    "additionalProperties": False,
                }
                if schema is not None and compiled.request.parts and not graph_job
                else schema
            )
            if compiled_nodes[node_id].local_outputs and not graph_job:
                raise ConfigurationError("graph nodes do not yet support local_outputs")

        for node_id in jobs:
            compile_node(node_id)
        _validate_graph_inputs(jobs, dependencies, compiled_nodes, output_schemas)
        weighted_parts = tuple(
            Part(
                id=part.id,
                content=part.content,
                splittable=part.splittable,
                metadata={
                    **part.metadata,
                    "logical_item_ids": _graph_logical_item_ids(part.id, compiled_nodes[part.id]),
                },
            )
            for part in parts
        )
        return CompiledJob(
            request=CompletionRequest(
                messages=(),
                parts=weighted_parts,
                splittable=False,
                metadata={"job_name": spec.name, "job_kind": JobKind.GRAPH.value},
            ),
            dependencies=dependencies,
            graph_node_jobs=compiled_nodes,
            semantic_identity={
                "nodes": {
                    node_id: _compiled_semantics(node_compiled)
                    for node_id, node_compiled in sorted(compiled_nodes.items())
                }
            },
        )

    def resolve_document(
        self, spec: DeclarativeJobSpec, resolver: JobSourceResolver
    ) -> Mapping[str, Any]:
        document = dict(spec.raw)
        jobs_value = document.get("jobs")
        if not isinstance(jobs_value, Mapping) or not jobs_value:
            raise ConfigurationError("graph jobs must define a non-empty jobs mapping")
        root = resolver.root
        resolved_jobs: dict[str, Any] = {}
        for node_id, value in jobs_value.items():
            if not isinstance(value, Mapping):
                raise ConfigurationError(f"jobs.{node_id} must be a mapping")
            node = cast(Mapping[str, Any], value)
            node_spec = _compiled_graph_node_spec(spec, node_id, node, root)
            if node_spec.pool_path is None and node_spec.compile_pool_config is None:
                raise ConfigurationError(f"jobs.{node_id}.pool is required")
            node_config = node_spec.compile_pool_config
            if node_config is None:
                assert node_spec.pool_path is not None
                node_config = load_pool_config(node_spec.pool_path, limits=resolver.document_limits)
            validate_pool_options(node_config)
            identity = self._restoration_identity_for_node(node_spec.kind)
            child = cast(JobCompiler, self._compiler_for_node(node_spec.kind))
            resolved_node = dict(node)
            if node_spec.pool_path is not None:
                resolved_node["pool"] = str(node_spec.pool_path)
            resolved_node["job"] = child.resolve_job(
                cast(Mapping[str, Any], node.get("job", {})),
                spec=node_spec,
                resolver=resolver,
            )
            resolved_node["resolved_pool"] = _jsonable(node_config.raw)
            resolved_node["resolved_compiler"] = identity.to_json()
            resolved_jobs[node_id] = resolved_node
        document["jobs"] = resolved_jobs
        return document

    def resolve_job(
        self,
        job: Mapping[str, Any],
        *,
        spec: DeclarativeJobSpec,
        resolver: JobSourceResolver,
    ) -> Mapping[str, Any]:
        raise ConfigurationError("graph jobs resolve through their nodes, not a job mapping")

    def _compiler_for_node(self, kind: str) -> RegisterableCompiler:
        if self._registry is None:
            raise RuntimeError("GraphCompiler must be registered before use")
        return self._registry.compiler(kind)

    def _restoration_identity_for_node(self, kind: str) -> CompilerIdentity:
        if self._registry is None:
            raise RuntimeError("GraphCompiler must be registered before use")
        return self._registry.restoration_identity(kind)

    def assert_restorable(self, spec: DeclarativeJobSpec) -> None:
        jobs_value = spec.raw.get("jobs")
        if not isinstance(jobs_value, Mapping):
            raise ConfigurationError("graph jobs must define a non-empty jobs mapping")
        for node_id, value in jobs_value.items():
            if not isinstance(node_id, str) or not node_id:
                raise ConfigurationError("graph node ids must be non-empty strings")
            if not isinstance(value, Mapping):
                raise ConfigurationError(f"jobs.{node_id} must be a mapping")
            kind_value = value.get("kind")
            if not isinstance(kind_value, str) or not kind_value.strip():
                raise ConfigurationError(f"jobs.{node_id}.kind must be a non-empty string")
            recorded = value.get("resolved_compiler")
            if recorded is None:
                raise RestorationUnavailableError(
                    f"graph node {node_id!r} has no recorded compiler identity; the run "
                    "was submitted without child pinning and cannot be verified"
                )
            recorded_identity = CompilerIdentity.from_json(recorded)
            installed = self._restoration_identity_for_node(kind_value.strip())
            if installed != recorded_identity:
                raise RestorationUnavailableError(
                    f"graph node {node_id!r} was compiled by "
                    f"{recorded_identity.name}@{recorded_identity.contract_version}, but the "
                    f"installed compiler for kind {kind_value.strip()!r} is "
                    f"{installed.name}@{installed.contract_version}; the run cannot be "
                    "reconstructed"
                )

    def project_result(self, result: object) -> object:
        items = getattr(result, "items", None)
        if not isinstance(items, Mapping):
            return result
        return {
            "nodes": tuple(
                {"node_id": node_id, "output": output} for node_id, output in items.items()
            ),
            "failures": getattr(result, "failures", ()),
        }

    def project_compiled_result(self, compiled: CompiledJob, result: object) -> object:
        projected = self.project_result(result)
        if not isinstance(projected, Mapping) or self._registry is None:
            return projected
        nodes = {part.id: json.loads(part.content) for part in compiled.request.parts}
        children = (
            {child.node_id: child.child_run_id for child in result.child_associations}
            if isinstance(result, RunResult)
            else {}
        )
        for value in cast(Mapping[str, Any], projected)["nodes"]:
            node = nodes[value["node_id"]]
            if "graph_job" in self._registry.descriptor(node["kind"]).capabilities:
                document = json.loads(value["output"])
                child_id = children.get(value["node_id"])
                if not isinstance(child_id, str) or not child_id:
                    raise ConfigurationError("graph child output lacks its durable association")
                if not isinstance(document, Mapping):
                    raise ConfigurationError("graph child output must be an object")
                if "run_id" in document and document["run_id"] != child_id:
                    raise ConfigurationError(
                        "graph child output conflicts with its durable run identity"
                    )
                value["output"] = document
                value["child_run_id"] = child_id
        return projected


def _graph_logical_item_ids(node_id: str, compiled: CompiledJob) -> tuple[str, ...]:
    items: list[str] = []
    for part in compiled.request.parts:
        record_ids = part.metadata.get("record_ids")
        if isinstance(record_ids, Sequence) and not isinstance(record_ids, (str, bytes)):
            items.extend(f"{node_id}:{item}" for item in record_ids)
        else:
            items.append(f"{node_id}:{part.id}")
    return tuple(items) or (node_id,)


def _decode_nested_json_payload(value: Any) -> Any:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        if isinstance(parsed, (Mapping, list)):
            return _decode_nested_json_payload(parsed)
        return value
    if isinstance(value, Mapping):
        return {str(key): _decode_nested_json_payload(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_nested_json_payload(item) for item in value]
    return value


def _panel_input(value: object, spec: DeclarativeJobSpec) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, Mapping):
        raise ConfigurationError("job.input must be content or a path mapping")
    data = cast(dict[str, Any], dict(value))
    if isinstance(data.get("content"), str):
        return data["content"]
    path_value = data.get("path")
    if not isinstance(path_value, str):
        raise ConfigurationError("job.input.path must be a non-empty path")
    root = spec.document_path.parent if spec.document_path else Path.cwd()
    return JobSourceResolver(root).text(path_value, target="job.input")


def _validate_graph(dependencies: Mapping[str, tuple[str, ...]]) -> None:
    nodes = set(dependencies)
    for node, needs in dependencies.items():
        missing = set(needs) - nodes
        if missing:
            raise ConfigurationError(
                f"jobs.{node}.needs references unknown nodes: {', '.join(sorted(missing))}"
            )
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> None:
        if node in visiting:
            raise ConfigurationError(f"graph contains a cycle at node {node!r}")
        if node in visited:
            return
        visiting.add(node)
        for dependency in dependencies[node]:
            visit(dependency)
        visiting.remove(node)
        visited.add(node)

    for node in dependencies:
        visit(node)


def _validate_graph_inputs(
    jobs: Mapping[str, Any],
    dependencies: Mapping[str, tuple[str, ...]],
    compiled_nodes: Mapping[str, CompiledJob],
    output_schemas: Mapping[str, Mapping[str, Any] | None],
) -> None:
    for node_id, raw_node in jobs.items():
        if not isinstance(raw_node, Mapping):
            continue
        inputs = raw_node.get("inputs", {})
        if not isinstance(inputs, Mapping):
            raise ConfigurationError(f"jobs.{node_id}.inputs must be a mapping")
        for input_name, binding in inputs.items():
            if not isinstance(binding, Mapping) or not isinstance(binding.get("from"), str):
                raise ConfigurationError(
                    f"jobs.{node_id}.inputs.{input_name} must contain a from reference"
                )
            reference = str(binding["from"])
            source = reference.split(".", 1)[0]
            if source not in jobs:
                raise ConfigurationError(
                    f"jobs.{node_id}.inputs.{input_name} references unknown node {source!r}"
                )
            if source not in dependencies[node_id]:
                raise ConfigurationError(
                    f"jobs.{node_id}.inputs.{input_name} references {source!r} "
                    "but it is not declared in needs"
                )
            selected_schema = _graph_output_schema_at(
                node_id=node_id,
                input_name=str(input_name),
                reference=reference,
                output_schema=output_schemas[source],
            )
            expected_schema = compiled_nodes[node_id].input_schemas.get(str(input_name))
            if (
                selected_schema is not None
                and expected_schema is not None
                and not _schemas_compatible(selected_schema, expected_schema)
            ):
                raise ConfigurationError(
                    f"jobs.{node_id}.inputs.{input_name} is schema-incompatible with "
                    f"upstream reference {reference!r}"
                )


def _graph_output_schema_at(
    *,
    node_id: str,
    input_name: str,
    reference: str,
    output_schema: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    segments = reference.split(".")[1:]
    if segments and segments[0] == "result":
        segments.pop(0)
    if output_schema is None:
        return None
    current = output_schema
    for segment in segments:
        content_schema = current.get("contentSchema")
        if current.get("type") == "string" and isinstance(content_schema, Mapping):
            current = content_schema
        properties = current.get("properties")
        items = current.get("items")
        if isinstance(properties, Mapping) and segment in properties:
            next_schema = properties[segment]
        elif isinstance(items, Mapping) and segment.isascii() and segment.isdecimal():
            next_schema = items
        else:
            raise ConfigurationError(
                f"jobs.{node_id}.inputs.{input_name} references output path "
                f"{reference!r} absent from the upstream schema"
            )
        if not isinstance(next_schema, Mapping):
            return None
        current = cast(Mapping[str, Any], next_schema)
    return current


def _schemas_compatible(produced: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    produced_types = _schema_types(produced)
    expected_types = _schema_types(expected)
    if produced_types and expected_types and produced_types.isdisjoint(expected_types):
        return False
    produced_enum = produced.get("enum")
    expected_enum = expected.get("enum")
    if isinstance(produced_enum, Sequence) and isinstance(expected_enum, Sequence):
        return bool(set(produced_enum) & set(expected_enum))
    return True


def _schema_types(schema: Mapping[str, Any]) -> set[str]:
    value = schema.get("type")
    if isinstance(value, str):
        return {value}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return {str(item) for item in value}
    return set()


def _compiled_graph_node_spec(
    graph: DeclarativeJobSpec,
    node_id: str,
    node: Mapping[str, Any],
    root: Path,
) -> DeclarativeJobSpec:
    execution = node.get("execution", {})
    if not isinstance(execution, Mapping):
        raise ConfigurationError(f"jobs.{node_id}.execution must be a mapping")
    if any(execution.get(key) is not None for key in ("stop_after_accepted", "max_parallel_parts")):
        raise ConfigurationError(
            "graph nodes do not support execution targets or parallel limits; "
            "use a standalone online job"
        )
    return _graph_node_spec(graph, node_id, node, root)


__all__ = [
    "CompletionCompiler",
    "GraphCompiler",
    "PanelCompiler",
]
