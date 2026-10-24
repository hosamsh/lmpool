
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lmpool.config import PoolConfig, PoolKind
from lmpool.errors import ConfigurationError
from lmpool.validation import expect_mapping
from lmpool_runs.declarative import DeclarativeJobSpec
from lmpool_runs.resolution import JobSourceResolver


def mapping(value: object, path: str) -> Mapping[str, Any]:
    return expect_mapping(value, path, error_cls=ConfigurationError)


def resolve_sources(
    job: Mapping[str, Any], keys: Sequence[str], resolver: JobSourceResolver
) -> Mapping[str, Any]:
    resolved = dict(job)
    for key in keys:
        value = job.get(key)
        if not isinstance(value, str):
            continue
        if not value.strip():
            raise ConfigurationError(f"job.{key} must be an inline value or a non-blank path")
        resolved[key] = resolver.document(value, target=f"job.{key}")
    return resolved


def resolved_job(spec: DeclarativeJobSpec, keys: Sequence[str]) -> Mapping[str, Any]:
    root = spec.document_path.parent if spec.document_path else Path.cwd()
    return resolve_sources(spec.job, keys, JobSourceResolver(root))


def require_online(config: PoolConfig, kind: str) -> None:
    if config.kind is not PoolKind.ONLINE:
        raise ConfigurationError(f"{kind} requires a standalone online pool")


def require_pool(spec: DeclarativeJobSpec, kind: str) -> PoolConfig:
    from lmpool.config import load_pool_config

    config = spec.compile_pool_config
    if config is None:
        if spec.pool_path is None:
            raise ConfigurationError(f"{kind} requires a pool configuration")
        config = load_pool_config(spec.pool_path)
    require_online(config, kind)
    return config


__all__ = [
    "mapping",
    "require_online",
    "require_pool",
    "resolve_sources",
    "resolved_job",
]
