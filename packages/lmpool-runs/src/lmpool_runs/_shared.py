
from __future__ import annotations

import asyncio
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lmpool.config import PoolKind, parse_pool_config
from lmpool.errors import (
    BackendError,
    CapacityTimeoutError,
    ConfigurationError,
    LMPoolError,
    RejectedResultError,
    StructuredOutputError,
    UnsupportedBackendError,
)
from lmpool.logging import get_logger
from lmpool.request import Message, Part

from lmpool_runs._semantics import _fingerprint
from lmpool_runs.declarative import DeclarativeJobSpec, JobKind, StateSpec, parse_job_spec

logger = get_logger("runs")

SETTLEMENT_RETRY_SECONDS = 1.0
COOLING_RETRY_FLOOR_SECONDS = 0.5

GRAPH_POOL_KIND = "graph"


class WorkerLeaseError(RuntimeError):
    pass


class GenerationMismatchError(RuntimeError):
    pass


class RunIntegrityError(LMPoolError):
    pass


def _part_logical_item_ids(part: Part) -> tuple[str, ...]:
    item_ids = part.metadata.get("logical_item_ids", part.metadata.get("record_ids"))
    if isinstance(item_ids, Sequence) and not isinstance(item_ids, (str, bytes)):
        normalized = tuple(str(item) for item in item_ids)
        if normalized:
            return normalized
    return (part.id,)


def _part_logical_weight(part: Part) -> int:
    return len(_part_logical_item_ids(part))


def _prompt_prefix_fingerprint(messages: Sequence[Message]) -> str:
    return _fingerprint(
        [{"role": message.role, "content": message.content} for message in messages]
    )


def _failure_stage(error: BaseException) -> str:
    if isinstance(error, (RejectedResultError, StructuredOutputError)):
        return "validation"
    if isinstance(error, CapacityTimeoutError):
        return "scheduling"
    if isinstance(error, UnsupportedBackendError):
        return "dispatch"
    return "execution"


def _failure_detail(error: BaseException) -> tuple[int | None, str | None, float | None]:
    if isinstance(error, BackendError):
        return error.status_code, error.provider_code, error.retry_after
    return None, None, None


async def _offload(function: Any, /, *args: Any, **kwargs: Any) -> Any:
    return await asyncio.to_thread(function, *args, **kwargs)


async def _sleep_or_stop(stop: asyncio.Event | None, timeout: float) -> None:
    if stop is None:
        await asyncio.sleep(timeout)
        return
    waiter = asyncio.create_task(stop.wait())
    sleeper = asyncio.create_task(asyncio.sleep(timeout))
    try:
        await asyncio.wait({waiter, sleeper}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        waiter.cancel()
        sleeper.cancel()
        await asyncio.gather(waiter, sleeper, return_exceptions=True)


def _new_run_id() -> str:
    timestamp = int(datetime.now(UTC).timestamp() * 1000).to_bytes(6, "big")
    value = int.from_bytes(timestamp + uuid.uuid4().bytes[:10], "big")
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    encoded = ["0"] * 26
    for index in range(25, -1, -1):
        value, remainder = divmod(value, 32)
        encoded[index] = alphabet[remainder]
    return "".join(encoded)


def _pool_kind(pool: object) -> PoolKind:
    value = getattr(pool, "kind", None)
    try:
        return PoolKind(value)
    except ValueError as exc:
        raise ConfigurationError("Execution pool must expose a typed online or batch kind") from exc


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _graph_node_spec(
    graph: DeclarativeJobSpec,
    node_id: str,
    node: Mapping[str, Any],
    root: Path,
) -> DeclarativeJobSpec:
    kind_value = node.get("kind")
    if not isinstance(kind_value, str) or not kind_value.strip():
        raise ConfigurationError(f"jobs.{node_id}.kind must be a non-empty string")
    kind = kind_value.strip()
    if kind == JobKind.GRAPH:
        raise ConfigurationError("nested graph nodes are not supported")
    pool_value = node.get("pool")
    job = node.get("job", {})
    if not isinstance(job, Mapping):
        raise ConfigurationError(f"jobs.{node_id}.job must be a mapping")
    resolved_pool = node.get("resolved_pool")
    compile_pool_config = None
    if resolved_pool is not None:
        if not isinstance(resolved_pool, Mapping):
            raise ConfigurationError(f"jobs.{node_id}.resolved_pool must be a mapping")
        compile_pool_config = parse_pool_config(
            dict(resolved_pool),
            source=f"graph node {node_id} resolved pool payload",
            interpolate_env=False,
        )
    if compile_pool_config is None and (not isinstance(pool_value, str) or not pool_value):
        raise ConfigurationError(f"jobs.{node_id}.pool must be a non-empty path")
    raw = {
        **node,
        "name": f"{graph.name}.{node_id}",
        "kind": kind,
        "pool": pool_value,
        "job": dict(job),
        "failure": node.get("failure", dict(graph.raw).get("failure", {})),
    }
    return replace(
        parse_job_spec(raw, base_path=root, allow_missing_pool=True),
        state=StateSpec(backend="sqlite", path=graph.state.path),
        document_path=graph.document_path,
        compile_pool_config=compile_pool_config,
        document_limits=graph.document_limits,
    )
