"""Structural response details, separate from billable usage."""

import re
from collections.abc import Mapping
from typing import Any

from lmpool.validation import field

_FINISH_REASON_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def sanitize_finish_reason(value: object) -> str | None:
    if isinstance(value, str) and _FINISH_REASON_RE.fullmatch(value) is not None:
        return value
    return None


def sanitize_reasoning_tokens(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def extract_reasoning_tokens(source: object) -> int | None:
    for usage in (field(source, "usage"), source):
        if usage is None:
            continue
        for details in (
            field(usage, "completion_tokens_details"),
            field(usage, "output_tokens_details"),
            usage,
        ):
            for key in ("reasoning_tokens", "thinking_tokens"):
                count = sanitize_reasoning_tokens(field(details, key))
                if count is not None:
                    return count
    return None


def sanitize_response_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Scrub unsafe stop identifiers before retaining provider response metadata."""

    result = dict(metadata)
    for key in ("finish_reason", "stop_reason"):
        if key in result:
            result[key] = sanitize_finish_reason(result[key])
    for key in ("stream", "response", "body", "result", "message"):
        nested = result.get(key)
        if isinstance(nested, Mapping):
            result[key] = sanitize_response_metadata(nested)
    choices = result.get("choices")
    if isinstance(choices, (list, tuple)):
        result["choices"] = [
            sanitize_response_metadata(choice) if isinstance(choice, Mapping) else choice
            for choice in choices
        ]
    return result
