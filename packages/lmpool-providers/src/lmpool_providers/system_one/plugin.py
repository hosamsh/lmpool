from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from lmpool.connections import ConnectionDescriptor
from lmpool.providers import PROVIDER_CONTRACT_VERSION, ProviderAdapter, ProviderCapabilities

from lmpool_providers.system_one.backend import (
    API_KEY_ENV,
    AUTH_ENV,
    DEFAULT_ENDPOINT,
    ENDPOINT_ENV,
    SystemOneBackend,
    system_one_url,
)


def _defaults(env: Mapping[str, str]) -> Mapping[str, Any]:
    return {
        "endpoint": env.get(ENDPOINT_ENV, DEFAULT_ENDPOINT),
        "credential": {"env": API_KEY_ENV},
        "options": {"auth": env.get(AUTH_ENV, "bearer")},
    }


def _scope(endpoint: str) -> str:
    parts = urlsplit(system_one_url(endpoint))
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


ADAPTER = ProviderAdapter(
    name="system_one",
    contract_version=PROVIDER_CONTRACT_VERSION,
    capabilities=ProviderCapabilities(
        online_completion=False,
        streaming=False,
        structured_output=False,
        provider_batch=False,
        decisions=True,
    ),
    backend_factory=SystemOneBackend,
    label="System One",
    connection=ConnectionDescriptor(
        identity="lmpool.system_one.connection",
        defaults=_defaults,
        backend_factory=lambda binding: SystemOneBackend(connection=binding),
        option_names=("auth",),
        endpoint_account=True,
        endpoint_scope=_scope,
        default_timeout_seconds=60,
    ),
)

__all__ = ["ADAPTER"]
