from collections.abc import Mapping, Sequence
from typing import Any


def effort_problem(
    options: Mapping[str, Any],
    *,
    pin: str,
    subset: str,
    levels: tuple[str, ...],
    enabled: bool | None = None,
) -> str | None:
    effort, supported = options.get(pin), options.get(subset)
    if enabled is False and (effort is not None or supported is not None):
        return f"provider_options.{pin} and {subset} conflict with supports_reasoning=false"
    if effort is not None and effort not in levels:
        return f"provider_options.{pin} must be one of: " + ", ".join(levels)
    if supported is not None:
        if (
            not isinstance(supported, Sequence)
            or isinstance(supported, (str, bytes))
            or not supported
            or any(item not in levels for item in supported)
            or len(set(supported)) != len(supported)
        ):
            return (
                f"provider_options.{subset} must be a non-empty sequence of unique levels from "
                + ", ".join(levels)
            )
        if effort is not None and effort not in supported:
            return f"provider_options.{pin} must belong to {subset}"
    return None
