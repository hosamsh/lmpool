
from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from lmpool.connections import ConnectionDescriptor
from lmpool.errors import ConfigurationError


def _azure_scope(endpoint: str) -> str:
    parts = urlsplit(endpoint)
    if parts.path not in {"", "/openai/v1"}:
        raise ConfigurationError(
            "Azure connection endpoint must be the resource root or /openai/v1"
        )
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


def _openai_defaults(env: Mapping[str, str]) -> Mapping[str, Any]:
    organization = env.get("OPENAI_ORG_ID", "")
    project = env.get("OPENAI_PROJECT_ID", "")
    return {
        "endpoint": env.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "account": f"organization:{organization}/project:{project}"
        if organization or project
        else "default",
        "credential": {"env": "OPENAI_API_KEY"},
        "options": {"organization": organization, "project": project},
    }


def _azure_defaults(env: Mapping[str, str]) -> Mapping[str, Any]:
    return {
        "endpoint": env.get("AZURE_OPENAI_ENDPOINT"),
        "api_version": env.get("AZURE_OPENAI_API_VERSION", "2024-05-01-preview"),
        "credential": {"env": "AZURE_OPENAI_API_KEY"},
    }


def _anthropic_defaults(env: Mapping[str, str]) -> Mapping[str, Any]:
    return {
        "endpoint": env.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
        "credential": {"env": "ANTHR_API_KEY" if "ANTHR_API_KEY" in env else "ANTHROPIC_API_KEY"},
    }


def openai_connection() -> ConnectionDescriptor:
    from .openai import OpenAIBackend

    return ConnectionDescriptor(
        identity="lmpool.openai.connection",
        defaults=_openai_defaults,
        backend_factory=lambda binding: OpenAIBackend(connection=binding),
        option_names=("organization", "project"),
    )


def azure_openai_connection() -> ConnectionDescriptor:
    from .openai import AzureOpenAIBackend

    return ConnectionDescriptor(
        identity="lmpool.azure_openai.connection",
        defaults=_azure_defaults,
        backend_factory=lambda binding: AzureOpenAIBackend(connection=binding),
        api_version_supported=True,
        api_version_required=True,
        endpoint_account=True,
        endpoint_scope=_azure_scope,
    )


def anthropic_connection() -> ConnectionDescriptor:
    from .anthropic import AnthropicBackend

    return ConnectionDescriptor(
        identity="lmpool.anthropic.connection",
        defaults=_anthropic_defaults,
        backend_factory=lambda binding: AnthropicBackend(connection=binding),
    )
