
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from lmpool.config import interpolate_value
from lmpool.documents import (
    DEFAULT_DOCUMENT_LIMITS,
    DocumentLimits,
    DocumentReadBudget,
    load_document,
)
from lmpool.errors import ConfigurationError
from lmpool.providers import ProviderRegistry
from lmpool.validation import mutable_json

from lmpool_runs.compilers import CompilerRegistry
from lmpool_runs.runtime import RuntimeConfig

from .resolver import resolve_configuration, validate_configuration
from .runtime import ResolvedRuntimeConfiguration, resolve_runtime_configuration
from .values import ApplicationConfig, absolute_base, mapping


def select_configuration_path(
    config_path: str | Path | None, *, env: Mapping[str, str], cwd: Path
) -> Path | None:
    base = absolute_base(Path(cwd))
    selected = config_path if config_path is not None else env.get("LMPOOL_CONFIG")
    if selected is not None:
        if not str(selected):
            raise ConfigurationError("workspace configuration selector must be a non-empty path")
        return base / selected
    conventional = base / "lmpool.yaml"
    return conventional if conventional.exists() or conventional.is_symlink() else None


def load_application_config(
    path: Path,
    *,
    bootstrap_limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
    read_budget: DocumentReadBudget | None = None,
) -> ApplicationConfig:
    if not path.is_absolute():
        raise ConfigurationError("load_application_config requires an absolute path")
    return ApplicationConfig(
        mapping(load_document(path, limits=bootstrap_limits, read_budget=read_budget), str(path)),
        base_path=path.parent,
        source=str(path),
        document_limits=bootstrap_limits,
    )


def inspect_configuration(
    *,
    config_path: str | Path | None = None,
    job_path: str | Path | None = None,
    env: Mapping[str, str],
    registry: CompilerRegistry,
    cwd: Path,
    bootstrap_limits: DocumentLimits | None = None,
    read_budget: DocumentReadBudget | None = None,
    strict: bool = False,
    provider_registry: ProviderRegistry | None = None,
) -> dict[str, Any]:
    environment = dict(env)
    base = absolute_base(Path(cwd))
    budget = DocumentReadBudget() if read_budget is None else read_budget
    config, host = load_configuration_context(
        config_path=config_path,
        env=environment,
        cwd=base,
        bootstrap_limits=bootstrap_limits,
        read_budget=budget,
    )
    bootstrap_limits = host.config.inputs.documents
    validation = validate_configuration(
        config,
        env=environment,
        registry=registry,
        strict=strict,
        provider_registry=provider_registry,
    )
    if job_path is None:
        return {
            **validation,
            "workspace": config.source,
            "runtime": host.inspection(),
            "preserved": [
                *validation["preserved"],
                *[
                    {"path": key, "value": "<redacted>"}
                    for key in config.document
                    if key in {"providers", "helpers", "extensions"}
                    or key
                    not in {"schema_version", "runtime", "pool_defaults", "job_defaults", "pools"}
                ],
            ],
        }
    source = base / job_path
    job = mapping(load_document(source, limits=bootstrap_limits, read_budget=budget), str(source))
    if job.get("kind") == "graph":
        from lmpool_runs.declarative import parse_job_spec, resolve_job_environment

        from .capture import configure_job

        graph = configure_job(
            parse_job_spec(
                resolve_job_environment(
                    job, env=environment, source=str(source), limits=bootstrap_limits
                ),
                base_path=source.parent,
                document_path=source,
            ),
            application_config=config,
            runtime_config=host.config,
            provider_registry=provider_registry,
            env=environment,
            registry=registry,
            document_limits=bootstrap_limits,
            read_budget=budget,
        )
        empty = ApplicationConfig({}, base_path=source.parent, document_limits=bootstrap_limits)
        nodes: dict[str, Any] = {}
        for name, node in mapping(graph.raw["jobs"], "jobs").items():
            node = mapping(node, f"jobs.{name}")
            inspected = resolve_configuration(
                empty,
                env={},
                registry=registry,
                pool=mapping(node["resolved_pool"], "resolved_pool"),
                pool_base_path=source.parent,
                job=node,
                job_base_path=source.parent,
                interpolate_inputs=False,
                provider_registry=provider_registry,
            ).inspection()
            inspected["origins"] = mutable_json(node["configuration"]["origins"])
            nodes[name] = inspected
        return {
            "workspace": config.source,
            "runtime": host.inspection(),
            "stage": "inspection",
            "execution_ready": False,
            "validation_scope": (
                "graph node pool fields, job policies and declared request capabilities"
            ),
            "unchecked": ["workload sources", "compiler semantics", "provider options"],
            "nodes": nodes,
        }
    selector = interpolate_value(
        job.get("pool"),
        "pool",
        env=environment,
        max_string_bytes=bootstrap_limits.max_expanded_string_bytes,
    )
    if isinstance(selector, Mapping):
        selector = mapping(selector, "pool")
        if (
            set(selector) != {"profile"}
            or not isinstance(selector["profile"], str)
            or not selector["profile"]
        ):
            raise ConfigurationError("pool selector must contain exactly one non-empty profile")
        result = resolve_configuration(
            config,
            env=environment,
            registry=registry,
            pool_profile=selector["profile"],
            job=job,
            job_base_path=source.parent,
            job_source=str(source),
            strict=strict,
            provider_registry=provider_registry,
        )
    elif isinstance(selector, str) and selector:
        pool_path = source.parent / selector
        pool = mapping(
            load_document(pool_path, limits=bootstrap_limits, read_budget=budget), str(pool_path)
        )
        result = resolve_configuration(
            config,
            env=environment,
            registry=registry,
            pool=pool,
            pool_base_path=pool_path.parent,
            pool_source=str(pool_path),
            job=job,
            job_base_path=source.parent,
            job_source=str(source),
            strict=strict,
            provider_registry=provider_registry,
        )
    else:
        raise ConfigurationError("job must select a pool path or {profile: name}")
    return {"workspace": config.source, **result.inspection()}


def load_configuration_context(
    *,
    config_path: str | Path | None = None,
    env: Mapping[str, str],
    cwd: Path,
    bootstrap_limits: DocumentLimits | None = None,
    read_budget: DocumentReadBudget | None = None,
    application_config: ApplicationConfig | None = None,
    runtime_config: RuntimeConfig | None = None,
) -> tuple[ApplicationConfig, ResolvedRuntimeConfiguration]:
    if application_config is not None and config_path is not None:
        raise ConfigurationError("select application_config or config_path, not both")
    if application_config is None:
        selected = select_configuration_path(config_path, env=env, cwd=cwd)
        application_config = (
            ApplicationConfig(
                {},
                base_path=cwd,
                source="builtin",
                document_limits=bootstrap_limits or DEFAULT_DOCUMENT_LIMITS,
            )
            if selected is None
            else load_application_config(
                selected,
                bootstrap_limits=bootstrap_limits or DEFAULT_DOCUMENT_LIMITS,
                read_budget=read_budget,
            )
        )
    host = resolve_runtime_configuration(
        application_config,
        env=env,
        cwd=cwd,
        runtime_config=runtime_config,
        document_ceiling=bootstrap_limits,
    )
    return replace(application_config, document_limits=host.config.inputs.documents), host
