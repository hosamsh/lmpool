from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from lmpool.errors import ConfigurationError
from lmpool.request_options import RequestOptions, Unset, request_options_schema
from lmpool.validation import mutable_json

REQUEST_FIELDS = (
    "max_output_tokens",
    "temperature",
    "reasoning_effort",
    "preferences",
    "output_token_expansion",
)


def job_request(job: Mapping[str, Any], *, fallback: int) -> RequestOptions:
    if "max_output_tokens" in job:
        raise ConfigurationError("output caps must use job.request.max_output_tokens")
    options = RequestOptions.from_mapping(
        job.get("request", {}), path="job.request", supported_fields=REQUEST_FIELDS
    )
    if options.max_output_tokens is None or isinstance(options.max_output_tokens, Unset):
        options = options.overlay(RequestOptions(max_output_tokens=fallback))
    return options


def job_request_schema(*, fallback: int) -> dict[str, Any]:
    schema = cast(dict[str, Any], mutable_json(request_options_schema()))
    schema["properties"]["max_output_tokens"]["default"] = fallback
    return schema
