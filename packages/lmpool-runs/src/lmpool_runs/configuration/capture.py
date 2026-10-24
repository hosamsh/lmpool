
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

from lmpool.config import PoolConfig, dump_pool_config, parse_pool_config
from lmpool.documents import (
    DEFAULT_DOCUMENT_LIMITS,
    DocumentLimits,
    DocumentReadBudget,
    load_document,
)
from lmpool.errors import ConfigurationError
from lmpool.providers import ProviderRegistry
from lmpool.request_options import REQUEST_OPTIONS_VERSION, RequestOptions, request_options_schema
from lmpool.validation import mutable_json

from lmpool_runs.compilers import CompilerRegistry, JobKindDescriptor
from lmpool_runs.declarative import (
    DeclarativeJobSpec,
    FailureSpec,
    ResumeSpec,
    StateSpec,
    parse_job_spec,
    resolve_job_environment,
)
from lmpool_runs.errors import RestorationUnavailableError
from lmpool_runs.runtime import RuntimeConfig

from .io import load_configuration_context
from .resolver import _default_layer, _environment, _expand, _sections, resolve_configuration
from .schema import selected_pool_schema
from .values import ApplicationConfig, mapping

CONFIGURATION_CONTRACT_VERSION = 3


def _overlay(base: Mapping[str, Any], higher: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for name, value in higher.items():
        if (
            name != "metadata"
            and isinstance(value, Mapping)
            and isinstance(result.get(name), Mapping)
        ):
            result[name] = _overlay(result[name], value)
        else:
            result[name] = mutable_json(value)
    return result


def _request_defaults(descriptor: JobKindDescriptor) -> RequestOptions:
    def defaults(schema: Mapping[str, Any]) -> dict[str, Any]:
        return {
            name: defaults(child) if "properties" in child else mutable_json(child["default"])
            for name, child in schema["properties"].items()
        }

    schema = (
        descriptor.config_schema.get("properties", {})
        .get("job", {})
        .get("properties", {})
        .get("request")
    )
    if not isinstance(schema, Mapping):
        schema = request_options_schema(supported_fields=descriptor.request_fields)
    return RequestOptions.from_mapping(defaults(schema))


def _identity(
    kind: str, registry: CompilerRegistry, workspace: ApplicationConfig
) -> dict[str, Any]:
    compiler = registry.restoration_identity(kind)
    return {
        "contract_version": CONFIGURATION_CONTRACT_VERSION,
        "request_contract_version": REQUEST_OPTIONS_VERSION,
        "compiler": compiler.to_json(),
        "request_fallback_owner": compiler.to_json(),
        "workspace_source": workspace.source,
    }


def assert_configuration_identity(
    document: Mapping[str, Any], registry: CompilerRegistry, *, path: str = "configuration"
) -> None:
    config = document.get("configuration")
    if config is not None:
        config = mapping(config, "captured configuration")
        if (
            type(config.get("contract_version")) is not int
            or config["contract_version"] != CONFIGURATION_CONTRACT_VERSION
            or type(config.get("request_contract_version")) is not int
            or config["request_contract_version"] != REQUEST_OPTIONS_VERSION
        ):
            raise RestorationUnavailableError(
                f"{path}: captured configuration owner contract is unavailable"
            )
        kind = document.get("kind")
        if not isinstance(kind, str):
            raise RestorationUnavailableError("captured configuration lacks its job kind")
        current = registry.restoration_identity(kind).to_json()
        if config.get("compiler") != current or config.get("request_fallback_owner") != current:
            raise RestorationUnavailableError(
                f"{path}: captured configuration compiler/fallback identity changed"
            )
    nodes = document.get("jobs", {})
    if isinstance(nodes, Mapping):
        for name, node in nodes.items():
            if isinstance(node, Mapping):
                assert_configuration_identity(node, registry, path=f"{path}.jobs.{name}")


def _standalone(
    document: Mapping[str, Any],
    *,
    workspace: ApplicationConfig,
    env: Mapping[str, str],
    registry: CompilerRegistry,
    base: Path,
    source: Path | None,
    pool_config: PoolConfig | None,
    graph_defaults: Mapping[str, Any] | None = None,
    read_budget: DocumentReadBudget | None = None,
    provider_registry: ProviderRegistry | None = None,
) -> DeclarativeJobSpec:
    selector = document.get("pool")
    profile: str | None = None
    pool_base = base
    if pool_config is not None:
        pool_payload = dump_pool_config(pool_config)
    elif isinstance(selector, Mapping):
        selector = mapping(selector, "pool")
        if (
            set(selector) != {"profile"}
            or not isinstance(selector["profile"], str)
            or not selector["profile"]
        ):
            raise ConfigurationError("pool selector must contain exactly one non-empty profile")
        profile = selector["profile"]
        pool_payload = None
    elif isinstance(selector, str) and selector:
        path = base / selector
        pool_base = path.parent
        payload = load_document(path, limits=workspace.document_limits, read_budget=read_budget)
        pool_payload = mapping(
            _expand(
                mapping(payload, str(path)),
                selected_pool_schema(),
                env=env,
                path=str(path),
                limits=workspace.document_limits,
            ),
            str(path),
        )
    else:
        raise ConfigurationError("job must select a pool path, named profile or typed pool_config")
    resolved = resolve_configuration(
        workspace,
        env=env,
        registry=registry,
        pool=pool_payload,
        pool_profile=profile,
        pool_base_path=pool_base,
        pool_source="typed pool" if pool_config is not None else str(selector),
        job=document,
        job_base_path=base,
        job_source=str(source or "programmatic"),
        interpolate_inputs=False,
        graph_defaults=graph_defaults,
        provider_registry=provider_registry,
    )
    kind = cast(str, document["kind"])
    fields = registry.descriptor(kind).request_fields
    fallback = _request_defaults(registry.descriptor(kind))
    options = fallback.overlay(resolved.request)
    if options.max_output_tokens is None and isinstance(fallback.max_output_tokens, int):
        options = options.overlay(RequestOptions(max_output_tokens=fallback.max_output_tokens))
    effective = cast(dict[str, Any], mutable_json(document))
    if "runtime" in effective:
        raise ConfigurationError("runtime settings belong to the host workspace, not a job")
    state = dict(mapping(effective.get("state", {}), "state"))
    if "path" not in state and resolved.runtime.config.state.path is not None:
        effective["state"] = {**state, "path": str(resolved.runtime.config.state.path)}
    policies = dict(mapping(mutable_json(resolved.job_policies), "job policies"))
    domain_defaults = dict(mapping(policies.pop("job", {}), "job defaults"))
    effective.update(policies)
    job = _overlay(domain_defaults, mapping(effective.get("job", {}), "job"))
    if "reduction" in registry.descriptor(kind).configuration_fields:
        if job.get("reduction") is None:
            job.pop("reduction", None)
        if isinstance(job.get("parts"), (list, tuple)):
            job["parts"] = [
                {key: item for key, item in part.items() if key != "reduction" or item is not None}
                if isinstance(part, Mapping)
                else part
                for part in job["parts"]
            ]
    if fields or "request" in job:
        job["request"] = options.to_config_dict()
    effective["job"] = job
    effective["configuration"] = document.get(
        "configuration",
        {
            **_identity(kind, registry, workspace),
            "origins": resolved.inspection()["origins"],
        },
    )
    payload = dump_pool_config(resolved.pool)
    payload.pop("request_defaults", None)
    effective["resolved_pool"] = payload
    if isinstance(selector, str):
        effective["pool"] = str(base / selector)
    spec = parse_job_spec(effective, base_path=base, document_path=source, allow_missing_pool=True)
    return replace(
        spec,
        compile_pool_config=parse_pool_config(payload, interpolate_env=False),
        document_limits=workspace.document_limits,
    )


def configure_job(
    spec: DeclarativeJobSpec,
    *,
    application_config: ApplicationConfig | None,
    env: Mapping[str, str],
    registry: CompilerRegistry,
    document_limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
    base_path: Path | None = None,
    read_budget: DocumentReadBudget | None = None,
    provider_registry: ProviderRegistry | None = None,
    runtime_config: RuntimeConfig | None = None,
) -> DeclarativeJobSpec:
    if "runtime" in spec.raw:
        raise ConfigurationError("runtime settings belong to the host workspace, not a job")
    base = spec.document_path.parent if spec.document_path is not None else base_path
    if base is None:
        raise ConfigurationError("programmatic configuration requires an explicit base_path")
    workspace = (
        ApplicationConfig({}, base_path=base, source="builtin", document_limits=document_limits)
        if application_config is None
        else replace(application_config, document_limits=document_limits)
    )
    if "configuration" in spec.raw:
        assert_configuration_identity(spec.raw, registry)
        workspace = ApplicationConfig(
            {}, base_path=base, source="captured", document_limits=document_limits
        )
        env = {}
    else:
        from .runtime import resolve_runtime_configuration

        host = resolve_runtime_configuration(
            workspace,
            env=env,
            cwd=base,
            runtime_config=runtime_config,
            document_ceiling=document_limits,
        ).config
        state = mapping(spec.raw.get("state", {}), "state")
        if "path" not in state and host.state.path is not None:
            spec = replace(
                spec,
                state=StateSpec(path=host.state.path),
                raw={
                    **spec.raw,
                    "state": {**state, "path": str(host.state.path)},
                },
            )
    if spec.kind != "graph":
        return _standalone(
            spec.raw,
            workspace=workspace,
            env=env,
            registry=registry,
            base=base,
            source=spec.document_path,
            pool_config=spec.compile_pool_config,
            provider_registry=provider_registry,
            read_budget=read_budget,
        )
    common, kinds = _sections(workspace, "job_defaults")
    overlays = _environment(env, registry)
    parent: dict[str, Any] = {"failure": asdict(FailureSpec()), "resume": asdict(ResumeSpec())}
    inherited: dict[str, Any] = {}
    for path, value in (
        ("job_defaults.common", common),
        ("job_defaults.kinds.graph", kinds.get("graph", {})),
    ):
        layers = [(value, workspace.source, True)] + [
            (raw, name, False) for raw, name in overlays.get(path, ())
        ]
        for raw, source_name, expand in layers:
            layer = _default_layer(
                raw,
                namespace="job_defaults",
                kind="graph",
                env=env,
                registry=registry,
                base=workspace.base_path,
                path=source_name,
                expand_env=expand,
                limits=document_limits,
            )
            parent = _overlay(
                parent, {key: layer[key] for key in ("failure", "resume") if key in layer}
            )
            if path != "job_defaults.common":
                inherited = _overlay(inherited, layer)
    explicit = {key: spec.raw[key] for key in ("failure", "resume", "job") if key in spec.raw}
    explicit = _default_layer(
        explicit,
        namespace="job_defaults",
        kind="graph",
        env=env,
        registry=registry,
        base=base,
        path="graph",
        expand_env=False,
        limits=document_limits,
    )
    inherited = _overlay(inherited, explicit)
    parent = _overlay(
        parent, {key: explicit[key] for key in ("failure", "resume") if key in explicit}
    )
    document = {
        **spec.raw,
        **parent,
        "configuration": spec.raw.get("configuration", _identity("graph", registry, workspace)),
    }
    nodes = mapping(spec.raw.get("jobs"), "jobs")
    effective_nodes: dict[str, Any] = {}
    for name, raw in nodes.items():
        node = mapping(raw, f"jobs.{name}")
        node_doc = {**node, "name": f"{spec.name}.{name}", "state": {"path": str(spec.state.path)}}
        captured = node.get("resolved_pool")
        typed = None if captured is None else parse_pool_config(captured, interpolate_env=False)
        child = _standalone(
            node_doc,
            workspace=workspace,
            env=env,
            registry=registry,
            base=base,
            source=spec.document_path,
            pool_config=typed,
            graph_defaults=inherited,
            provider_registry=provider_registry,
            read_budget=read_budget,
        )
        child_doc = dict(child.raw)
        child_doc.pop("name", None)
        child_doc.pop("state", None)
        child_doc["resolved_compiler"] = registry.restoration_identity(child.kind).to_json()
        effective_nodes[name] = child_doc
    document["jobs"] = effective_nodes
    return replace(
        parse_job_spec(document, base_path=base, document_path=spec.document_path),
        document_limits=document_limits,
    )


def load_configured_job(
    path: str | Path,
    *,
    config_path: str | Path | None = None,
    env: Mapping[str, str],
    registry: CompilerRegistry,
    cwd: Path,
    bootstrap_limits: DocumentLimits | None = None,
    read_budget: DocumentReadBudget | None = None,
    provider_registry: ProviderRegistry | None = None,
    application_config: ApplicationConfig | None = None,
    runtime_config: RuntimeConfig | None = None,
) -> DeclarativeJobSpec:
    budget = DocumentReadBudget() if read_budget is None else read_budget
    workspace, host = load_configuration_context(
        config_path=config_path,
        env=env,
        cwd=cwd,
        bootstrap_limits=bootstrap_limits,
        read_budget=budget,
        application_config=application_config,
        runtime_config=runtime_config,
    )
    bootstrap_limits = host.config.inputs.documents
    source = cwd / path
    document = resolve_job_environment(
        mapping(load_document(source, limits=bootstrap_limits, read_budget=budget), str(source)),
        env=env,
        source=str(source),
        limits=bootstrap_limits,
    )
    if "runtime" in document:
        raise ConfigurationError("runtime settings belong to the host workspace, not a job")
    state = dict(mapping(document.get("state", {}), "state"))
    if "path" not in state and host.config.state.path is not None:
        document = {**document, "state": {**state, "path": str(host.config.state.path)}}
    if document.get("kind") != "graph":
        workspace = (
            ApplicationConfig({}, base_path=cwd, source="builtin", document_limits=bootstrap_limits)
            if workspace is None
            else workspace
        )
        return _standalone(
            document,
            workspace=workspace,
            env=env,
            registry=registry,
            base=source.parent,
            source=source,
            pool_config=None,
            provider_registry=provider_registry,
            read_budget=budget,
        )
    return configure_job(
        parse_job_spec(document, base_path=source.parent, document_path=source),
        application_config=workspace,
        provider_registry=provider_registry,
        env=env,
        registry=registry,
        document_limits=bootstrap_limits,
        runtime_config=host.config,
        read_budget=budget,
    )
