
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from lmpool.documents import validate_document
from lmpool.errors import ConfigurationError
from lmpool.serialization import canonical_hash
from lmpool.validation import mutable_json

from lmpool_runs.compilers import CompilerRegistry

from .values import ApplicationConfig, frozen, mapping


def helper_schema(registry: CompilerRegistry) -> dict[str, Any]:
    root: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
    for descriptor in registry.configuration_descriptors():
        node = root
        parts = descriptor.name.split(".")
        for part in parts[:-1]:
            node = node["properties"].setdefault(
                part, {"type": "object", "properties": {}, "additionalProperties": False}
            )
        node["properties"][parts[-1]] = {
            **cast(dict[str, Any], mutable_json(descriptor.schema)),
            "x-owner": descriptor.owner,
            "x-capture": "explicit helper report/artifact",
            "x-configuration-version": descriptor.version,
        }
    return root


def helper_environment(env: Mapping[str, str], registry: CompilerRegistry) -> dict[str, Any]:
    from .resolver import _decode_env

    result: dict[str, Any] = {}
    for name in sorted(env):
        if not name.startswith("LMPOOL__HELPERS__"):
            continue
        parts = name.removeprefix("LMPOOL__HELPERS__").lower().split("__")
        node = helper_schema(registry)
        target = result
        for part in parts[:-1]:
            node = node.get("properties", {}).get(part, {})
            if not node:
                raise ConfigurationError(f"{name} does not address registered helper settings")
            target = target.setdefault(part, {})
        leaf = node.get("properties", {}).get(parts[-1])
        if not isinstance(leaf, Mapping):
            raise ConfigurationError(f"{name} does not address a registered helper scalar")
        target[parts[-1]] = _decode_env(env[name], leaf, name)
    return result


@dataclass(frozen=True, slots=True)
class ResolvedHelperConfiguration:
    options: Any = field(repr=False)
    document: Mapping[str, Any] = field(repr=False)
    identity: Mapping[str, Any]
    source: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "document", frozen(self.document, "helper options"))
        object.__setattr__(self, "identity", frozen(self.identity, "helper identity"))

    @property
    def fingerprint(self) -> str:
        return canonical_hash({"identity": self.identity, "options": self.document})


def resolve_helper_configuration(
    config: ApplicationConfig, name: str, *, env: Mapping[str, str], registry: CompilerRegistry
) -> ResolvedHelperConfiguration:
    from .resolver import _expand, _Layers

    descriptor = registry.configuration_descriptor(name)
    authored = mapping(config.document.get("helpers", {}), "helpers")
    overlays = helper_environment(env, registry)
    for part in name.split("."):
        authored = mapping(authored.get(part, {}), f"helpers.{name}")
        overlays = mapping(overlays.get(part, {}), f"helpers.{name}")
    expanded = _expand(
        authored, descriptor.schema, env=env, path=f"helpers.{name}", limits=config.document_limits
    )
    layers = _Layers()
    layers.add(
        expanded, prefix="", source=config.source, declared=f"helpers.{name}", base=config.base_path
    )
    layers.add(
        overlays, prefix="", source="environment", declared=f"helpers.{name}", base=config.base_path
    )
    validate_document(layers.values, source=f"helpers.{name}", limits=config.document_limits)
    options = descriptor.load(layers.values)
    document = descriptor.dump(options)
    validate_document(document, source=f"helpers.{name}", limits=config.document_limits)
    return ResolvedHelperConfiguration(options, document, descriptor.identity(), config.source)


def validate_helpers(
    config: ApplicationConfig, *, env: Mapping[str, str], registry: CompilerRegistry
) -> None:
    overlays = helper_environment(env, registry)
    schema = helper_schema(registry)

    def check(
        data: Mapping[str, Any], environment: Mapping[str, Any], node: Mapping[str, Any], path: str
    ) -> None:
        for name in data.keys() | environment.keys():
            child = node.get("properties", {}).get(name)
            if child is None:
                raise ConfigurationError(f"{path}.{name} has no registered configuration owner")
            full = f"{path}.{name}"
            if "x-configuration-version" in child:
                resolve_helper_configuration(
                    config, full.removeprefix("helpers."), env=env, registry=registry
                )
            else:
                check(
                    mapping(data.get(name, {}), full),
                    mapping(environment.get(name, {}), full),
                    child,
                    full,
                )

    check(mapping(config.document.get("helpers", {}), "helpers"), overlays, schema, "helpers")
