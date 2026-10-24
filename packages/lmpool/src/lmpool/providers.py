
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from lmpool.connections import ConnectionDescriptor
from lmpool.errors import ProviderCapabilityError, UnknownProviderError
from lmpool.logging import get_logger

if TYPE_CHECKING:
    from lmpool.backends.base import Backend
    from lmpool.decision.types import DecisionBackend
    from lmpool.model import ModelSpec

logger = get_logger("providers")

PROVIDER_CONTRACT_VERSION = 2
PROVIDER_ENTRY_POINT_GROUP = "lmpool.providers"

__all__ = [
    "PROVIDER_CONTRACT_VERSION",
    "PROVIDER_ENTRY_POINT_GROUP",
    "ProviderAdapter",
    "ProviderCapabilities",
    "ProviderRegistry",
    "validate_provider_models",
]


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    online_completion: bool = True
    streaming: bool = False
    structured_output: bool = False
    provider_batch: bool = False
    decisions: bool = False


@dataclass(frozen=True, slots=True)
class ProviderAdapter:
    name: str
    contract_version: int
    capabilities: ProviderCapabilities
    backend_factory: Callable[[], Backend | DecisionBackend]
    label: str = ""
    model_validator: Callable[[ModelSpec], None] | None = None
    connection: ConnectionDescriptor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("provider adapter name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        if self.contract_version != PROVIDER_CONTRACT_VERSION:
            raise ProviderCapabilityError(
                f"provider adapter {self.name!r} declares contract version "
                f"{self.contract_version}; this lmpool implements version "
                f"{PROVIDER_CONTRACT_VERSION}"
            )


@runtime_checkable
class _EntryPointLike(Protocol):
    @property
    def name(self) -> str: ...

    def load(self) -> object: ...


@dataclass(slots=True)
class ProviderRegistry:
    _adapters: dict[str, ProviderAdapter] = field(default_factory=dict)

    def __init__(self, adapters: Iterable[ProviderAdapter] = ()) -> None:
        self._adapters = {}
        for adapter in adapters:
            self.register(adapter)

    def register(self, adapter: ProviderAdapter, *, allow_override: bool = False) -> None:
        existing = self._adapters.get(adapter.name)
        if existing is not None and not allow_override:
            raise ProviderCapabilityError(
                f"provider {adapter.name!r} is already registered; pass "
                "allow_override=True to replace it deliberately"
            )
        self._adapters[adapter.name] = adapter

    def adapter(self, name: str) -> ProviderAdapter | None:
        return self._adapters.get(name)

    def require(self, name: str) -> ProviderAdapter:
        adapter = self._adapters.get(name)
        if adapter is None:
            raise UnknownProviderError(
                f"no provider adapter is registered for {name!r}; install the "
                f"provider's adapter package, register a {name!r} adapter on this "
                "registry, or inject a backend under the model/provider name"
            )
        return adapter

    def require_capability(self, name: str, *, capability: str) -> ProviderAdapter:
        adapter = self.require(name)
        if not getattr(adapter.capabilities, capability, False):
            raise ProviderCapabilityError(
                f"provider {name!r} does not support {capability}; its adapter "
                f"declares capabilities {adapter.capabilities}"
            )
        return adapter

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._adapters))


def validate_provider_models(models: Iterable[ModelSpec], registry: ProviderRegistry) -> None:
    for model in models:
        adapter = registry.adapter(model.provider)
        validator = None if adapter is None else adapter.model_validator
        if validator is not None:
            validator(model)
        elif model.provider_options:
            raise ProviderCapabilityError(
                f"model {model.name!r} sets provider_options, but provider "
                f"{model.provider!r} accepts none"
            )


def _adapters_from_entry_points(entries: Sequence[_EntryPointLike]) -> list[ProviderAdapter]:
    adapters: list[ProviderAdapter] = []
    for entry in entries:
        value = entry.load()
        if isinstance(value, ProviderAdapter):
            adapters.append(value)
            continue
        if not callable(value):
            raise ProviderCapabilityError(
                f"provider plugin entry point {entry.name!r} ({PROVIDER_ENTRY_POINT_GROUP}) "
                "must resolve to a ProviderAdapter or a zero-argument factory returning one"
            )
        factory = cast(Callable[[], ProviderAdapter], value)
        built = factory()
        if not isinstance(built, ProviderAdapter):
            raise ProviderCapabilityError(
                f"provider plugin entry point {entry.name!r} ({PROVIDER_ENTRY_POINT_GROUP}) "
                f"resolved to {type(built).__name__}; expected a ProviderAdapter"
            )
        adapters.append(built)
    return adapters


def discovered_providers(*, entries: Sequence[_EntryPointLike] | None = None) -> ProviderRegistry:
    registry = ProviderRegistry()
    if entries is None:
        from importlib.metadata import entry_points

        entries = entry_points(group=PROVIDER_ENTRY_POINT_GROUP)
    for adapter in _adapters_from_entry_points(entries):
        registry.register(adapter)
        logger.info("lmpool.providers.plugin_registered", extra={"provider": adapter.name})
    return registry
