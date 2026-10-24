
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from lmpool.config import PoolKind, pool_default_fields
from lmpool.connections import connection_profile_schema
from lmpool.providers import PROVIDER_CONTRACT_VERSION, ProviderRegistry, discovered_providers
from lmpool.request_options import REQUEST_OPTIONS_VERSION, request_options_schema, request_settings
from lmpool.schema import pool_json_schema
from lmpool.validation import mutable_json

from lmpool_runs.compilers import CompilerRegistry, JobKindDescriptor
from lmpool_runs.job_schema import job_json_schema
from lmpool_runs.runtime import RUNTIME_CONTRACT_VERSION, runtime_schema


def configuration_catalogue(*, registry: CompilerRegistry) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []

    def identity(kind: str) -> Any:
        value = getattr(registry.compiler(kind), "identity", None)
        return None if value is None else value.to_json()

    def walk(schema: Mapping[str, Any], path: str, owner: str, capture: str) -> None:
        if not isinstance(schema, Mapping):
            return
        owner = schema.get("x-owner", owner)
        capture = schema.get("x-capture", capture)
        properties = schema.get("properties", {})
        if properties:
            for name, child in properties.items():
                walk(child, f"{path}.{name}" if path else name, owner, capture)
        additional = schema.get("additionalProperties")
        if isinstance(additional, Mapping):
            walk(additional, f"{path}.*", owner, capture)
        for index, alternative in enumerate(schema.get("oneOf", ())):
            walk(alternative, f"{path}[{index}]", owner, capture)
        if schema.get("type") == "array" and isinstance(schema.get("items"), Mapping):
            walk(schema["items"], f"{path}[]", owner, capture)
        if not properties and not isinstance(additional, Mapping) and not schema.get("oneOf"):
            entries.append(
                {
                    "path": path,
                    "owner": schema.get("x-owner", owner),
                    "capture": schema.get("x-capture", capture),
                    "merge": schema.get("x-merge", "replace"),
                    "unit": schema.get("x-unit"),
                    "scope": "host"
                    if path.startswith("runtime.")
                    else "connection"
                    if path.startswith("providers.")
                    else "job"
                    if path.startswith(("jobs.", "job_defaults."))
                    else "helper"
                    if path.startswith("helpers.")
                    else "pool",
                    "default": mutable_json(schema.get("default")),
                    "has_default": "default" in schema,
                    "accepted": mutable_json(schema),
                }
            )

    workspace = configuration_schema(registry=registry)
    for name, schema in workspace["properties"].items():
        if name == "extensions":
            continue
        walk(
            schema,
            name,
            "lmpool-runs" if name in {"runtime", "job_defaults", "schema_version"} else "lmpool",
            "operational" if name == "runtime" else "semantic",
        )
    for descriptor in registry.descriptors():
        walk(descriptor.config_schema, f"jobs.{descriptor.kind}", descriptor.kind, "semantic")
    return {
        "settings": sorted(entries, key=lambda item: item["path"]),
        "owners": {
            item.kind: {
                "identity": identity(item.kind),
                "request_fields": list(item.request_fields),
                "configuration_fields": list(item.configuration_fields),
            }
            for item in registry.descriptors()
        },
    }


def pool_defaults_schema(kind: PoolKind | None = None) -> dict[str, Any]:
    properties = pool_json_schema()["properties"]
    return {
        "type": "object",
        "properties": {
            name: mutable_json(request_options_schema())
            if name == "request_defaults"
            else properties[name]
            for name in pool_default_fields(kind)
        },
        "additionalProperties": False,
    }


def selected_pool_schema() -> dict[str, Any]:
    schema = dict(pool_json_schema())
    schema["properties"] = {
        **schema["properties"],
        "request_defaults": mutable_json(request_options_schema()),
    }
    return schema


def job_defaults_schema(
    request_fields: tuple[str, ...] | None = None,
    *,
    descriptor: JobKindDescriptor | None = None,
) -> dict[str, Any]:
    common = job_json_schema()["properties"]
    return {
        "type": "object",
        "properties": {
            "failure": {**common["failure"], "additionalProperties": False},
            "resume": {**common["resume"], "additionalProperties": False},
            "job": {
                "type": "object",
                "properties": {
                    **(
                        {
                            name: mutable_json(
                                descriptor.config_schema["properties"]["job"]["properties"][name]
                            )
                            for name in descriptor.configuration_fields
                        }
                        if descriptor is not None
                        else {}
                    ),
                    "request": mutable_json(
                        request_options_schema(supported_fields=request_fields)
                    ),
                },
                "additionalProperties": False,
            },
        },
        "additionalProperties": False,
    }


def configuration_schema(
    *, registry: CompilerRegistry, provider_registry: ProviderRegistry | None = None
) -> dict[str, Any]:
    from .helpers import helper_schema

    descriptors = registry.descriptors()
    providers = provider_registry or discovered_providers()
    profile_schemas = []
    for name in providers.names():
        adapter = providers.require(name)
        if adapter.connection is not None:
            schema = connection_profile_schema(adapter.connection.option_names)
            schema["properties"]["provider"] = {"const": name}
            schema["properties"]["timeout_seconds"]["default"] = (
                adapter.connection.default_timeout_seconds
            )
            if not adapter.connection.api_version_supported:
                schema["properties"]["api_version"] = {"type": "null"}
            elif adapter.connection.api_version_required:
                schema["properties"]["api_version"] = {"type": "string", "minLength": 1}
            if not adapter.connection.endpoint_account:
                schema["required"].append("account")
            profile_schemas.append(schema)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "lmpool workspace configuration v1",
        "type": "object",
        "properties": {
            "schema_version": {"const": 1, "type": "integer", "default": 1},
            "pool_defaults": {
                "type": "object",
                "properties": {
                    "common": pool_defaults_schema(),
                    "kinds": {
                        "type": "object",
                        "properties": {kind.value: pool_defaults_schema(kind) for kind in PoolKind},
                        "additionalProperties": True,
                    },
                },
                "additionalProperties": True,
            },
            "job_defaults": {
                "type": "object",
                "properties": {
                    "common": job_defaults_schema(),
                    "kinds": {
                        "type": "object",
                        "properties": {
                            item.kind: job_defaults_schema(item.request_fields, descriptor=item)
                            for item in descriptors
                        },
                        "additionalProperties": True,
                    },
                },
                "additionalProperties": True,
            },
            "pools": {"type": "object", "additionalProperties": selected_pool_schema()},
            "runtime": runtime_schema(),
            "providers": {
                "type": "object",
                "description": "Provider connection profiles with env credential references.",
                "additionalProperties": {"oneOf": profile_schemas} if profile_schemas else False,
            },
            "helpers": helper_schema(registry),
            "extensions": {"type": "object", "description": "Preserved, unconsumed and redacted."},
        },
        "additionalProperties": True,
        "x-lmpool": {
            "stage": "inspection",
            "submission_defaults": True,
            "runtime_contract_version": RUNTIME_CONTRACT_VERSION,
            "provider_contract_version": PROVIDER_CONTRACT_VERSION,
            "request_contract_version": REQUEST_OPTIONS_VERSION,
            "job_request_fields": {item.kind: list(item.request_fields) for item in descriptors},
            "request_settings": [
                {
                    "path": item.path,
                    "owner": item.owner,
                    "version": item.contract_version,
                    "unit": item.unit,
                    "merge": item.merge,
                    "capture": item.capture,
                    "secret": item.secret,
                    "null_meaning": item.null_meaning,
                    "schema": mutable_json(item.json_schema()),
                }
                for item in request_settings()
            ],
        },
    }
