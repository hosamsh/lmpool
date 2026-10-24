
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from lmpool.config import (
    PoolKind,
    dump_pool_config,
    interpolate_value,
    parse_pool_config,
    validate_pool_defaults,
)
from lmpool.connections import (
    resolve_connection_profile,
    resolve_model_connections,
    validate_profile_environment,
)
from lmpool.documents import DEFAULT_DOCUMENT_LIMITS, DocumentLimits, parse_json, validate_document
from lmpool.errors import ConfigurationError
from lmpool.providers import ProviderRegistry, discovered_providers
from lmpool.request_options import REQUEST_OPTIONS_VERSION, RequestOptions
from lmpool.tracing import JobTraceConfig
from lmpool.validation import mutable_json

from lmpool_runs._composition import validate_request_options
from lmpool_runs.compilers import CompilerRegistry
from lmpool_runs.declarative import FailureSpec, ResumeSpec

from .runtime import resolve_runtime_configuration
from .schema import job_defaults_schema, pool_defaults_schema, selected_pool_schema
from .values import (
    ApplicationConfig,
    ConfigValue,
    PreservedSection,
    ResolvedConfiguration,
    ValueOrigin,
    absolute_base,
    frozen,
    mapping,
)


class _Layers:
    def __init__(self) -> None:
        self.values: dict[str, Any] = {}
        self.history: dict[str, list[ConfigValue]] = {}

    def add(
        self, value: Mapping[str, Any], *, prefix: str, source: str, declared: str, base: Path
    ) -> None:
        def merge(target: dict[str, Any], data: Mapping[str, Any], path: str, origin: str) -> None:
            for key, item in data.items():
                name = f"{path}.{key}" if path else key
                declaration = f"{origin}.{key}" if origin else key
                if isinstance(item, Mapping) and key not in {"metadata", "provider_options"}:
                    previous = target.get(key)
                    if not isinstance(previous, Mapping):
                        self.history.pop(name, None)
                    nested = dict(previous) if isinstance(previous, Mapping) else {}
                    target[key] = nested
                    merge(nested, item, name, declaration)
                else:
                    target[key] = mutable_json(item)
                    self.history.setdefault(name, []).append(
                        ConfigValue(item, source, declaration, base)
                    )
                    for child in tuple(self.history):
                        if child.startswith(name + "."):
                            del self.history[child]

        merge(self.values, value, prefix, declared)

    def origins(self) -> dict[str, ValueOrigin]:
        return {
            path: ValueOrigin(items[-1], tuple(items[:-1])) for path, items in self.history.items()
        }


def _check_fields(value: Mapping[str, Any], schema: Mapping[str, Any], path: str) -> None:
    properties = schema.get("properties", {})
    for name, item in value.items():
        if name in {"metadata", "extensions"}:
            mapping(item, f"{path}.{name}")
            continue
        if name not in properties:
            raise ConfigurationError(f"{path}.{name} is not supported in this configuration scope")
        child = properties[name]
        if isinstance(item, Mapping) and "properties" in child:
            _check_fields(item, child, f"{path}.{name}")


def _pool_extras(value: Any, schema: Mapping[str, Any], path: str) -> list[PreservedSection]:
    preserved: list[PreservedSection] = []
    if isinstance(value, Mapping):
        for name, item in value.items():
            child = f"{path}.{name}"
            if name in {"metadata", "extensions"}:
                preserved.append(PreservedSection(child, "inert", item))
                continue
            if name not in schema.get("properties", {}):
                preserved.append(PreservedSection(child, "unconsumed", item))
            elif name == "provider_options" and item:
                preserved.append(PreservedSection(child, "unchecked", item))
            else:
                preserved.extend(_pool_extras(item, schema["properties"][name], child))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            preserved.extend(_pool_extras(item, schema.get("items", {}), f"{path}[{index}]"))
    return preserved


def _expand(
    value: Any,
    schema: Mapping[str, Any],
    *,
    env: Mapping[str, str],
    path: str,
    limits: DocumentLimits,
    budget: list[int] | None = None,
) -> Any:
    remaining = [limits.max_expanded_string_bytes] if budget is None else budget
    if isinstance(value, Mapping):
        properties = schema.get("properties", {})
        return {
            name: _expand(
                item,
                properties[name],
                env=env,
                path=f"{path}.{name}",
                limits=limits,
                budget=remaining,
            )
            if name in properties and name not in {"metadata", "provider_options", "connection"}
            else mutable_json(item)
            for name, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _expand(
                item,
                schema.get("items", {}),
                env=env,
                path=f"{path}[{index}]",
                limits=limits,
                budget=remaining,
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, str):
        expanded = str(interpolate_value(value, path, env=env, max_string_bytes=remaining[0]))
        remaining[0] -= len(expanded.encode("utf-8"))
        kinds = schema.get("type", ())
        if (
            "${" in value
            and "string" not in kinds
            and any(kind in kinds for kind in ("integer", "number", "boolean"))
        ):
            return parse_json(str(expanded), source=path)
        return expanded
    return value


def _decode_env(value: str, schema: Mapping[str, Any], name: str) -> Any:
    kinds = schema.get("type", ())
    if kinds == "object" or kinds == "array" or "object" in kinds or "array" in kinds:
        raise ConfigurationError(f"{name} must address a registered scalar leaf")
    if any(kind in kinds for kind in ("integer", "number", "boolean")):
        result = parse_json(value, source=name)
        if isinstance(result, (Mapping, list, str)):
            raise ConfigurationError(f"{name} requires a JSON scalar of the target type")
        return result
    return value


def _environment(
    env: Mapping[str, str], registry: CompilerRegistry
) -> dict[str, list[tuple[dict[str, Any], str]]]:
    overlays: dict[str, list[tuple[dict[str, Any], str]]] = {}
    for name in sorted(env):
        if not name.startswith("LMPOOL__"):
            continue
        parts = name.removeprefix("LMPOOL__").lower().split("__")
        namespace = parts[0]
        if namespace == "runtime":
            continue
        if namespace == "helpers":
            from .helpers import helper_environment

            helper_environment(env, registry)
            continue
        if namespace == "providers":
            if len(parts) < 3:
                raise ConfigurationError(f"{name} must address a declared provider profile scalar")
            continue
        if len(parts) < 3 or namespace not in {"pool_defaults", "job_defaults"}:
            raise ConfigurationError(f"{name} does not address an implemented configuration path")
        kind: str | None = None
        if parts[1] == "common":
            count = 2
        elif parts[1] == "kinds" and len(parts) >= 4:
            kind = parts[2]
            count = 3
        else:
            raise ConfigurationError(f"{name} has an unsupported defaults scope")
        if namespace == "pool_defaults":
            if kind is not None and kind not in {item.value for item in PoolKind}:
                raise ConfigurationError(f"{name} selects an unsupported pool kind")
            schema = pool_defaults_schema(None if kind is None else PoolKind(kind))
        else:
            fields = None if kind is None else registry.descriptor(kind).request_fields
            schema = job_defaults_schema(
                fields, descriptor=None if kind is None else registry.descriptor(kind)
            )
        for part in parts[count:]:
            properties = schema.get("properties", {})
            if part not in properties:
                raise ConfigurationError(f"{name} does not address a registered setting")
            schema = properties[part]
        value = _decode_env(env[name], schema, name)
        nested = value
        for part in reversed(parts[count:]):
            nested = {part: nested}
        overlays.setdefault(".".join(parts[:count]), []).append((nested, name))
    return overlays


def _sections(config: ApplicationConfig, name: str) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    section = mapping(config.document.get(name, {}), name)
    for key in section:
        if key not in {"common", "kinds"}:
            raise ConfigurationError(f"{name}.{key} is not supported")
    return mapping(section.get("common", {}), name + ".common"), mapping(
        section.get("kinds", {}), name + ".kinds"
    )


def _default_layer(
    value: object,
    *,
    namespace: str,
    kind: str | None,
    env: Mapping[str, str],
    registry: CompilerRegistry,
    base: Path,
    path: str,
    expand_env: bool = True,
    limits: DocumentLimits = DEFAULT_DOCUMENT_LIMITS,
) -> Mapping[str, Any]:
    if namespace == "pool_defaults":
        pool_kind = None if kind is None else PoolKind(kind)
        schema = pool_defaults_schema(pool_kind)
    else:
        fields = None if kind is None else registry.descriptor(kind).request_fields
        schema = job_defaults_schema(
            fields, descriptor=None if kind is None else registry.descriptor(kind)
        )
    data = mapping(value, path)
    validate_document(data, source=path, limits=limits)
    expanded_value = (
        _expand(data, schema, env=env, path=path, limits=limits)
        if expand_env
        else mutable_json(data)
    )
    validate_document(expanded_value, source=path, limits=limits)
    expanded = dict(mapping(expanded_value, path))
    if namespace == "pool_defaults":
        validate_pool_defaults(expanded, kind=pool_kind, source=path)
        _resolve_trace_path(expanded, base)
    else:
        request = mapping(expanded.get("job", {}), path + ".job").get("request", {})
        RequestOptions.from_mapping(request, path=path + ".job.request", supported_fields=fields)
        _policies(expanded)
        if kind is not None:
            compiler = registry.compiler(kind)
            validator = getattr(compiler, "validate_defaults", None)
            settings = {
                name: item
                for name, item in mapping(expanded.get("job", {}), path + ".job").items()
                if name != "request"
            }
            if settings:
                if not callable(validator):
                    raise ConfigurationError(f"{kind} does not consume domain defaults")
                validator(settings)
    _check_fields(expanded, schema, path)
    return frozen(expanded, path)


def _resolve_trace_path(data: dict[str, Any], base: Path) -> None:
    trace = data.get("trace_config")
    if isinstance(trace, Mapping) and "root" in trace:
        data["trace_config"] = {**trace, "root": str(base / trace["root"])}


def _policies(data: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "failure": asdict(FailureSpec.from_mapping(data.get("failure", {}))),
        "resume": asdict(ResumeSpec.from_mapping(data.get("resume", {}))),
    }


def validate_configuration(
    config: ApplicationConfig,
    *,
    env: Mapping[str, str],
    registry: CompilerRegistry,
    strict: bool = False,
    provider_registry: ProviderRegistry | None = None,
) -> dict[str, Any]:
    environment = dict(env)
    providers = provider_registry or discovered_providers()
    profiles = mapping(config.document.get("providers", {}), "providers")
    validate_profile_environment(profiles, env=environment, registry=providers)
    overlays = _environment(environment, registry)
    for namespace in ("providers", "helpers", "extensions", "pools"):
        mapping(config.document.get(namespace, {}), namespace)
    runtime = resolve_runtime_configuration(
        config, env=environment, cwd=config.base_path, document_ceiling=config.document_limits
    )
    for namespace in ("pool_defaults", "job_defaults"):
        common, kinds = _sections(config, namespace)
        selected = [(None, common)] + (list(kinds.items()) if strict else [])
        for kind, value in selected:
            path = f"{namespace}.common" if kind is None else f"{namespace}.kinds.{kind}"
            if namespace == "pool_defaults" and kind is not None:
                if kind not in {item.value for item in PoolKind}:
                    raise ConfigurationError(f"{path} selects an unsupported pool kind")
            _default_layer(
                value,
                namespace=namespace,
                kind=kind,
                env=environment,
                registry=registry,
                base=config.base_path,
                path=path,
                limits=config.document_limits,
            )
            for layer, name in overlays.get(path, ()):
                _default_layer(
                    layer,
                    namespace=namespace,
                    kind=kind,
                    env=environment,
                    registry=registry,
                    base=config.base_path,
                    path=name,
                    expand_env=False,
                    limits=config.document_limits,
                )
    if strict:
        from .helpers import validate_helpers

        validate_helpers(config, env=environment, registry=registry)
        known = {
            "schema_version",
            "pool_defaults",
            "job_defaults",
            "pools",
            "runtime",
            "providers",
            "helpers",
            "extensions",
        }
        for key, value in config.document.items():
            if key not in known or (key == "extensions" and value):
                raise ConfigurationError(f"{key} is preserved but has no implemented consumer")
        for profile in mapping(config.document.get("pools", {}), "pools"):
            _check_fields(
                mapping(config.document["pools"][profile], f"pools.{profile}"),
                selected_pool_schema(),
                f"pools.{profile}",
            )
            resolve_configuration(
                config,
                env=environment,
                registry=registry,
                pool_profile=profile,
                provider_registry=providers,
            )
        for name, profile in profiles.items():
            resolve_connection_profile(
                profile,
                registry=providers,
                env=environment,
                profile_name=name,
                limits=config.document_limits,
            )
        for descriptor in registry.descriptors():
            common, _ = _sections(config, "job_defaults")
            _default_layer(
                common,
                namespace="job_defaults",
                kind=descriptor.kind,
                env=environment,
                registry=registry,
                base=config.base_path,
                path="job_defaults.common",
                limits=config.document_limits,
            )
            for layer, name in overlays.get("job_defaults.common", ()):
                _default_layer(
                    layer,
                    namespace="job_defaults",
                    kind=descriptor.kind,
                    env=environment,
                    registry=registry,
                    base=config.base_path,
                    path=name,
                    expand_env=False,
                    limits=config.document_limits,
                )
    preserved = []
    for namespace in ("pool_defaults", "job_defaults"):
        _, kinds = _sections(config, namespace)
        preserved.extend(
            {"path": f"{namespace}.kinds.{kind}", "status": "inactive", "value": "<redacted>"}
            for kind in kinds
        )
    preserved.extend(
        {"path": f"pools.{name}", "status": "inactive", "value": "<redacted>"}
        for name in mapping(config.document.get("pools", {}), "pools")
    )
    return {
        "stage": "inspection",
        "valid": True,
        "strict": strict,
        "execution_ready": False,
        "preserved": preserved,
        "runtime": runtime.inspection(),
    }


def _check_profiles(data: Mapping[str, Any], config: ApplicationConfig) -> None:
    profiles = mapping(config.document.get("providers", {}), "providers")
    for key in ("connection_profile", "profile", "provider_profiles"):
        if key in data:
            raise ConfigurationError(f"pool.{key}: provider profile binding is not implemented")
    models = data.get("models", ())
    if not isinstance(models, (list, tuple)):
        return
    for index, model in enumerate(models):
        if not isinstance(model, Mapping):
            continue
        provider = model.get("provider")
        if (
            isinstance(provider, str)
            and provider in profiles
            and discovered_providers().adapter(provider) is None
        ):
            raise ConfigurationError(
                f"pool.models[{index}].provider names a workspace profile; "
                "use a registered provider identifier and connection_profile"
            )


def resolve_configuration(
    config: ApplicationConfig,
    *,
    env: Mapping[str, str],
    registry: CompilerRegistry,
    pool: Mapping[str, Any] | None = None,
    pool_profile: str | None = None,
    pool_base_path: Path | None = None,
    pool_source: str = "pool",
    job: Mapping[str, Any] | None = None,
    job_base_path: Path | None = None,
    job_source: str = "job",
    request_overrides: RequestOptions | None = None,
    strict: bool = False,
    interpolate_inputs: bool = True,
    graph_defaults: Mapping[str, Any] | None = None,
    provider_registry: ProviderRegistry | None = None,
) -> ResolvedConfiguration:
    if job is not None and "runtime" in job:
        raise ConfigurationError("runtime settings belong to the host workspace, not a job")
    environment = dict(env)
    validate_configuration(
        config,
        env=environment,
        registry=registry,
        strict=strict,
        provider_registry=provider_registry,
    )
    overlays = _environment(environment, registry)
    if (pool is None) == (pool_profile is None):
        raise ConfigurationError("select exactly one pool document or pool_profile")
    if pool_profile is not None:
        pools = mapping(config.document.get("pools", {}), "pools")
        if pool_profile not in pools:
            raise ConfigurationError(f"pools.{pool_profile} is not defined")
        pool = mapping(pools[pool_profile], f"pools.{pool_profile}")
        pool_base = config.base_path
        pool_source = config.source
        pool_declared = f"pools.{pool_profile}"
    else:
        if pool_base_path is None:
            raise ConfigurationError("an explicit pool document requires pool_base_path")
        pool_base = absolute_base(Path(pool_base_path))
        pool_declared = "pool"
    assert pool is not None
    pool_schema = selected_pool_schema()
    validate_document(pool, source=pool_declared, limits=config.document_limits)
    selected = (
        _expand(
            pool, pool_schema, env=environment, path=pool_declared, limits=config.document_limits
        )
        if interpolate_inputs or pool_profile is not None
        else mutable_json(pool)
    )
    selected = dict(mapping(selected, pool_declared))
    validate_document(selected, source=pool_declared, limits=config.document_limits)
    if strict:
        _check_fields(selected, pool_schema, pool_declared)
    _check_profiles(selected, config)
    try:
        pool_kind = PoolKind(selected.get("kind"))
    except (ValueError, TypeError):
        raise ConfigurationError("selected pool kind must be online or batch") from None
    for key in (
        ("retry", "circuit_breaker", "execution", "decision_defaults")
        if pool_kind is PoolKind.BATCH
        else ("batch",)
    ):
        if key in selected and selected[key] is not None:
            raise ConfigurationError(f"pool.{key} is not supported by {pool_kind.value} pools")
    _resolve_trace_path(selected, pool_base)
    pool_layers, request_layers, policies = _Layers(), _Layers(), _Layers()
    baseline = dump_pool_config(
        parse_pool_config(
            {"kind": pool_kind.value, "models": selected.get("models")}, interpolate_env=False
        )
    )
    pool_layers.add(
        {key: value for key, value in baseline.items() if key not in {"kind", "models"}},
        prefix="pool",
        source="owner:lmpool",
        declared="pool",
        base=pool_base,
    )

    def add_pool(data: Mapping[str, Any], source: str, declared: str, base: Path) -> None:
        trace = data.get("trace_config")
        if (
            isinstance(trace, Mapping)
            and "root" not in trace
            and not isinstance(pool_layers.values.get("trace_config"), Mapping)
        ):
            pool_layers.add(
                {"trace_config": {"root": str(base / JobTraceConfig().root)}},
                prefix="pool",
                source="owner:lmpool.trace_config",
                declared=declared,
                base=base,
            )
        pool_layers.add(data, prefix="pool", source=source, declared=declared, base=base)
        options = RequestOptions.from_mapping(
            data.get("request_defaults", {}), path=declared + ".request_defaults"
        )
        options.require_supported()
        request_layers.add(
            options.to_config_dict(),
            prefix="request",
            source=source,
            declared=declared + ".request_defaults",
            base=base,
        )

    common, kinds = _sections(config, "pool_defaults")
    for path, kind, raw in (
        ("pool_defaults.common", None, common),
        (f"pool_defaults.kinds.{pool_kind.value}", pool_kind.value, kinds.get(pool_kind.value, {})),
    ):
        layer = _default_layer(
            raw,
            namespace="pool_defaults",
            kind=kind,
            env=environment,
            registry=registry,
            base=config.base_path,
            path=path,
            limits=config.document_limits,
        )
        add_pool(layer, config.source, path, config.base_path)
        for raw_env, name in overlays.get(path, ()):
            layer = _default_layer(
                raw_env,
                namespace="pool_defaults",
                kind=kind,
                env=environment,
                registry=registry,
                base=config.base_path,
                path=path,
                expand_env=False,
                limits=config.document_limits,
            )
            add_pool(layer, f"env:{name}", path, config.base_path)
    add_pool(frozen(selected, pool_declared), pool_source, pool_declared, pool_base)
    typed_pool = parse_pool_config(pool_layers.values, interpolate_env=False)
    providers = discovered_providers() if provider_registry is None else provider_registry
    typed_pool = replace(
        typed_pool,
        models=resolve_model_connections(
            typed_pool.models,
            registry=providers,
            env=environment,
            profiles=mapping(config.document.get("providers", {}), "providers"),
            limits=config.document_limits,
        ),
    )
    bound_payload = dump_pool_config(typed_pool)
    validate_document(
        bound_payload, source="resolved pool connections", limits=config.document_limits
    )
    typed_pool = parse_pool_config(bound_payload, interpolate_env=False)
    identities: dict[str, Any] = {
        "workspace_contract_version": 1,
        "request_contract_version": REQUEST_OPTIONS_VERSION,
    }
    if job is not None:
        validate_document(job, source=job_source, limits=config.document_limits)
        if job_base_path is None:
            raise ConfigurationError("an explicit job requires job_base_path")
        job_base = absolute_base(Path(job_base_path))
        kind = job.get("kind")
        if not isinstance(kind, str):
            raise ConfigurationError("job kind must be a string")
        if kind == "graph":
            raise ConfigurationError(
                "resolve graph documents through inspect_configuration or configure_job"
            )
        fields = registry.descriptor(kind).request_fields
        identity = registry.restoration_identity(kind)
        identities["compiler"] = {
            "name": identity.name,
            "contract_version": identity.contract_version,
        }
        policies.add(
            {"failure": asdict(FailureSpec()), "resume": asdict(ResumeSpec())},
            prefix="job",
            source="owner:lmpool-runs",
            declared="job",
            base=job_base,
        )
        common_jobs, job_kinds = _sections(config, "job_defaults")
        layers: list[tuple[Mapping[str, Any], str, str, Path]] = []
        for path, raw in (
            ("job_defaults.common", common_jobs),
            (f"job_defaults.kinds.{kind}", job_kinds.get(kind, {})),
        ):
            layer = _default_layer(
                raw,
                namespace="job_defaults",
                kind=kind,
                env=environment,
                registry=registry,
                base=config.base_path,
                path=path,
                limits=config.document_limits,
            )
            layers.append((layer, config.source, path, config.base_path))
            for raw_env, name in overlays.get(path, ()):
                layer = _default_layer(
                    raw_env,
                    namespace="job_defaults",
                    kind=kind,
                    env=environment,
                    registry=registry,
                    base=config.base_path,
                    path=path,
                    expand_env=False,
                    limits=config.document_limits,
                )
                layers.append((layer, f"env:{name}", path, config.base_path))
        if graph_defaults is not None:
            graph_job = mapping(graph_defaults.get("job", {}), "graph.defaults.job")
            if graph_job.keys() - {"request"}:
                raise ConfigurationError("graph.defaults.job supports only shared request defaults")
            inherited = _default_layer(
                graph_defaults,
                namespace="job_defaults",
                kind=kind,
                env=environment,
                registry=registry,
                base=job_base,
                path="graph.defaults",
                expand_env=False,
                limits=config.document_limits,
            )
            layers.append((inherited, job_source, "graph.defaults", job_base))
        local = {key: job[key] for key in ("failure", "resume") if key in job}
        payload = mapping(job.get("job", {}), "job.job")
        configurable = ("request", *registry.descriptor(kind).configuration_fields)
        local["job"] = {name: payload[name] for name in configurable if name in payload}
        expanded = _default_layer(
            local,
            namespace="job_defaults",
            kind=kind,
            env=environment,
            registry=registry,
            base=job_base,
            path="job",
            limits=config.document_limits,
            expand_env=interpolate_inputs,
        )
        layers.append((expanded, job_source, "", job_base))
        for layer, source, declared, base in layers:
            policies.add(
                {key: layer[key] for key in ("failure", "resume") if key in layer},
                prefix="job",
                source=source,
                declared=declared,
                base=base,
            )
            domain = {
                name: item for name, item in layer.get("job", {}).items() if name != "request"
            }
            if domain:
                policies.add(
                    {"job": domain}, prefix="job", source=source, declared=declared, base=base
                )
            request_layers.add(
                layer.get("job", {}).get("request", {}),
                prefix="request",
                source=source,
                declared=(declared + "." if declared else "") + "job.request",
                base=base,
            )
        RequestOptions.from_mapping(request_layers.values, supported_fields=fields)
        _policies(policies.values)
    if request_overrides is not None:
        request_overrides.require_supported(None if job is None else fields)
        request_layers.add(
            request_overrides.to_config_dict(),
            prefix="request",
            source="programmatic",
            declared="request",
            base=pool_base,
        )
    preserved: list[PreservedSection] = []
    known = {"schema_version", "runtime", "pool_defaults", "job_defaults", "pools"}
    for name, value in config.document.items():
        if name not in known:
            preserved.append(PreservedSection(name, "unconsumed", value))
    for namespace, active in (
        ("pool_defaults", pool_kind.value),
        ("job_defaults", None if job is None else job.get("kind")),
    ):
        common_values, kind_values = _sections(config, namespace)
        if namespace == "job_defaults" and job is None and common_values:
            preserved.append(PreservedSection(namespace + ".common", "inactive", common_values))
        for name, value in kind_values.items():
            if name != active:
                preserved.append(PreservedSection(f"{namespace}.kinds.{name}", "inactive", value))
    for name, value in mapping(config.document.get("pools", {}), "pools").items():
        if name != pool_profile:
            preserved.append(PreservedSection(f"pools.{name}", "inactive", value))
    preserved.extend(_pool_extras(selected, pool_schema, "pool"))
    active_scopes = {"pool_defaults.common", f"pool_defaults.kinds.{pool_kind.value}"}
    if job is not None:
        active_scopes.update({"job_defaults.common", f"job_defaults.kinds.{job.get('kind')}"})
    for scope, inactive_layers in overlays.items():
        if scope not in active_scopes:
            for layer, name in inactive_layers:
                preserved.append(PreservedSection(f"env:{name}", "inactive", layer))
    origins = {**pool_layers.origins(), **request_layers.origins(), **policies.origins()}
    origins = {
        path: value
        for path, value in origins.items()
        if path.split(".")[1] in pool_schema["properties"] or not path.startswith("pool.")
    }
    validate_request_options(pool_kind, RequestOptions.from_mapping(request_layers.values))
    return ResolvedConfiguration(
        typed_pool,
        RequestOptions.from_mapping(request_layers.values),
        frozen(policies.values, "job policies"),
        MappingProxyType(origins),
        tuple(preserved),
        frozen(identities, "configuration identities"),
        resolve_runtime_configuration(
            config, env=environment, cwd=config.base_path, document_ceiling=config.document_limits
        ),
    )
