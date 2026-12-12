from __future__ import annotations

from lmpool.errors import ConfigurationError
from lmpool.request_options import (
    RequestOptions,
    RequestOutputExpansionOptions,
    RequestPreferenceOptions,
    Unset,
)


def validate_request_options(options: RequestOptions) -> None:
    options.require_supported()
    expansion = options.output_token_expansion
    if isinstance(expansion, RequestOutputExpansionOptions) and expansion.enabled is True:
        raise ConfigurationError(
            "batch request.output_token_expansion.enabled is not supported; "
            "configure an explicit max_output_tokens for batch pools"
        )
    preferences = options.preferences
    if not isinstance(preferences, RequestPreferenceOptions):
        return
    for name in ("timeout_seconds", "first_chunk_timeout_seconds", "stream_transport"):
        value = getattr(preferences, name)
        if isinstance(value, Unset) or value is None or value is False:
            continue
        raise ConfigurationError(
            f"batch request.preferences.{name} is not supported; "
            "use batch lifetime/polling and provider transport policy"
        )
