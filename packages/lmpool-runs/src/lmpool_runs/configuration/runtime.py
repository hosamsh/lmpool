
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from lmpool.config import interpolate_value
from lmpool.documents import DEFAULT_DOCUMENT_LIMITS, DocumentLimits, parse_json, validate_document
from lmpool.errors import ConfigurationError
from lmpool.validation import mutable_json

from lmpool_runs.runtime import RuntimeConfig, RuntimeStateConfig, runtime_schema

from .values import ApplicationConfig, mapping


@dataclass(frozen=True, slots=True)
class ResolvedRuntimeConfiguration:
    config: RuntimeConfig
    origins: Mapping[str, tuple[Mapping[str, Any], ...]]

    def inspection(self) -> dict[str, Any]:
        return {
            "effective": self.config.to_config_dict(),
            "origins": {
                name: {"winner": dict(items[-1]), "displaced": [dict(item) for item in items[:-1]]}
                for name, items in self.origins.items()
            },
        }


def resolve_runtime_configuration(
    application_config: ApplicationConfig | None,
    *,
    env: Mapping[str, str],
    cwd: Path,
    runtime_config: RuntimeConfig | None = None,
    document_ceiling: DocumentLimits | None = None,
) -> ResolvedRuntimeConfiguration:
    base = cwd if application_config is None else application_config.base_path
    if not base.is_absolute():
        raise ConfigurationError("runtime configuration requires an absolute base path")
    data = RuntimeConfig().to_config_dict()
    schema = runtime_schema()
    history: dict[str, list[Mapping[str, Any]]] = {}

    def layer(
        target: dict[str, Any],
        value: Mapping[str, Any],
        node: Mapping[str, Any],
        source: str,
        path: str,
        *,
        expand: bool,
        path_base: Path | None = None,
    ) -> None:
        declared_base = base if path_base is None else path_base
        for name, item in value.items():
            child = f"{path}.{name}"
            if name not in node["properties"]:
                raise ConfigurationError(f"{child} has no implemented runtime consumer")
            contract = node["properties"][name]
            if "properties" in contract:
                layer(
                    target[name],
                    mapping(item, child),
                    contract,
                    source,
                    child,
                    expand=expand,
                    path_base=declared_base,
                )
                continue
            limit = (
                application_config.document_limits.max_expanded_string_bytes
                if application_config is not None
                else DEFAULT_DOCUMENT_LIMITS.max_expanded_string_bytes
            )
            if isinstance(item, str) and len(item.encode("utf-8")) > limit:
                raise ConfigurationError(f"{child} exceeds max_expanded_string_bytes limit")
            if expand and isinstance(item, str):
                limit = (
                    application_config.document_limits.max_expanded_string_bytes
                    if application_config is not None
                    else 64 * 1024 * 1024
                )
                authored = item
                item = str(interpolate_value(item, child, env=env, max_string_bytes=limit))
                if "${" in authored and contract["type"] in ("number", "integer"):
                    item = parse_json(item, source=child)
            if path == "runtime.state" and item is not None:
                if not isinstance(item, str) or not item.strip():
                    raise ConfigurationError(f"{child} must be a non-empty path or null")
                item = str((declared_base / Path(item).expanduser()).resolve())
            target[name] = item
            history.setdefault(child, []).append(
                MappingProxyType(
                    {
                        "value": item,
                        "source": source,
                        "declared_path": child,
                        "base_path": str(declared_base),
                    }
                )
            )

    layer(
        data,
        mapping(mutable_json(data), "runtime defaults"),
        schema,
        "owner:lmpool-runs",
        "runtime",
        expand=False,
    )
    if application_config is not None:
        layer(
            data,
            mapping(application_config.document.get("runtime", {}), "runtime"),
            schema,
            application_config.source,
            "runtime",
            expand=True,
        )
    for name in sorted(env):
        if not name.startswith("LMPOOL__RUNTIME"):
            continue
        parts = name.lower().split("__")[2:]
        node = schema
        for part in parts:
            if part not in node.get("properties", {}):
                raise ConfigurationError(f"{name} does not address a registered runtime setting")
            node = node["properties"][part]
        if not parts or "properties" in node:
            raise ConfigurationError(f"{name} must address a scalar runtime setting")
        kinds = node["type"]
        raw = env[name]
        item = (
            parse_json(raw, source=name) if kinds in ("number", "integer") or raw == "null" else raw
        )
        nested: Any = item
        for part in reversed(parts):
            nested = {part: nested}
        layer(data, nested, schema, f"env:{name}", "runtime", expand=False)
    if runtime_config is not None:
        runtime_config.require_supported()
        layer(
            data,
            runtime_config.to_config_dict(),
            schema,
            "programmatic",
            "runtime",
            expand=False,
            path_base=cwd,
        )
    validate_document(
        data,
        source="resolved runtime",
        limits=DEFAULT_DOCUMENT_LIMITS
        if application_config is None
        else application_config.document_limits,
    )
    if document_ceiling is not None:
        for item in fields(document_ceiling):
            name = item.name
            maximum = getattr(document_ceiling, name)
            requested = data["inputs"]["documents"][name]
            if type(requested) is int and requested > maximum:
                data["inputs"]["documents"][name] = maximum
                path = f"runtime.inputs.documents.{name}"
                history[path].append(
                    MappingProxyType(
                        {
                            "value": maximum,
                            "source": "host:document-ceiling",
                            "declared_path": path,
                            "base_path": str(base),
                        }
                    )
                )
    config = RuntimeConfig.from_mapping(data)
    if config.state.index_path is None:
        from lmpool_runs.index import RunIndexConfig

        maximum = (
            DEFAULT_DOCUMENT_LIMITS.max_expanded_string_bytes
            if application_config is None
            else application_config.document_limits.max_expanded_string_bytes
        )
        for variable in ("LMPOOL_RUN_INDEX", "XDG_STATE_HOME"):
            if len(env.get(variable, "").encode("utf-8")) > maximum:
                raise ConfigurationError(f"{variable} exceeds max_expanded_string_bytes limit")
        index_path = RunIndexConfig.from_environment(env, cwd=cwd).path
        config = replace(
            config,
            state=RuntimeStateConfig(config.state.path, index_path),
        )
        history["runtime.state.index_path"].append(
            MappingProxyType(
                {
                    "value": str(index_path),
                    "source": "env:LMPOOL_RUN_INDEX"
                    if env.get("LMPOOL_RUN_INDEX")
                    else "env:XDG_STATE_HOME"
                    if env.get("XDG_STATE_HOME")
                    else "owner:lmpool-runs.index",
                    "declared_path": "runtime.state.index_path",
                    "base_path": str(cwd),
                }
            )
        )
    validate_document(
        config.to_config_dict(),
        source="resolved runtime paths",
        limits=DEFAULT_DOCUMENT_LIMITS
        if application_config is None
        else application_config.document_limits,
    )
    return ResolvedRuntimeConfiguration(
        config, MappingProxyType({name: tuple(items) for name, items in history.items()})
    )
