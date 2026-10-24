
from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping, Sequence
from typing import Any

from .errors import ProviderCapabilityError
from .logging import get_logger
from .model import ModelSpec
from .providers import ProviderRegistry

logger = get_logger("backend_construction")


def _cleanup_failed(owned: Sequence[Any]) -> None:
    async def close() -> None:
        for backend in reversed(owned):
            closer = getattr(backend, "aclose", None)
            if closer is not None:
                try:
                    result = closer()
                    if inspect.isawaitable(result):
                        await result
                except Exception:
                    logger.exception("lmpool.backends.failed_construction_cleanup")

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(close())
    else:
        cleanup = loop.create_task(close())
        cleanup.add_done_callback(lambda task: task.result())


def build_provider_backends(
    models: Sequence[ModelSpec],
    provided: Mapping[str, Any],
    registry: ProviderRegistry,
    *,
    capability: str,
    protocol: type | None = None,
    existing: Mapping[str, Any] | None = None,
    skip_unsupported: bool = False,
    protocol_error: type[Exception] = ProviderCapabilityError,
) -> tuple[dict[str, Any], tuple[Any, ...]]:
    keys = {
        model.name: model.connection.backend_identity
        if model.connection is not None
        else model.provider
        for model in models
    }
    groups = {
        provider: {keys[m.name] for m in models if m.provider == provider}
        for provider in {m.provider for m in models}
    }
    for provider, identities in groups.items():
        if (
            provider in provided
            and len(identities) > 1
            and any(m.name not in provided for m in models if m.provider == provider)
        ):
            raise ProviderCapabilityError(
                "multiple connections require backends injected by model name"
            )
    plans = []
    for model in models:
        backend = provided.get(model.name, provided.get(model.provider))
        if backend is None and existing is not None:
            backend = existing.get(model.name)
        adapter = registry.adapter(model.provider)
        if backend is None:
            if adapter is None:
                if skip_unsupported:
                    continue
                adapter = registry.require_capability(model.provider, capability=capability)
            if not getattr(adapter.capabilities, capability, False):
                if skip_unsupported or (
                    capability == "online_completion" and adapter.capabilities.decisions
                ):
                    continue
                registry.require_capability(model.provider, capability=capability)
        plans.append((model, backend, adapter))
    result = dict(provided)
    owned: list[Any] = []
    cache: dict[str, Any] = {}
    try:
        for model, backend, adapter in plans:
            if backend is None:
                key = keys[model.name]
                if key not in cache:
                    assert adapter is not None
                    if model.connection is not None:
                        assert adapter.connection is not None
                        backend = adapter.connection.backend_factory(model.connection)
                    else:
                        backend = adapter.backend_factory()
                    if all(item is not backend for item in owned):
                        owned.append(backend)
                    cache[key] = backend
                backend = cache[key]
            if protocol is not None and not isinstance(backend, protocol):
                raise protocol_error(
                    f"provider {model.provider!r} backend does not implement {protocol.__name__}"
                )
            result[model.name] = backend
            if len(groups[model.provider]) == 1:
                result.setdefault(model.provider, backend)
    except BaseException:
        _cleanup_failed(owned)
        raise
    return result, tuple(owned)
