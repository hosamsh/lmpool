
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from lmpool.errors import BackendError, ConfigurationError, FailureKind
from lmpool.validation import freeze_mapping


@dataclass(frozen=True, slots=True)
class ScriptedFault:
    classification: FailureKind
    message: str
    status_code: int | None
    retry_after: float | None
    extra: Mapping[str, Any]

    @classmethod
    def parse(cls, value: object) -> ScriptedFault:
        if not isinstance(value, Mapping):
            raise ConfigurationError("scripted fault must be an object")
        if any(not isinstance(key, str) for key in value):
            raise ConfigurationError("scripted fault keys must be strings")
        value = cast(Mapping[str, Any], value)
        try:
            classification = FailureKind(value.get("classification"))
        except ValueError as exc:
            raise ConfigurationError("invalid scripted fault classification") from exc
        message = value.get("message", "scripted classified failure")
        status = value.get("status_code")
        retry = value.get("retry_after")
        if not isinstance(message, str) or not message:
            raise ConfigurationError("scripted fault message must be a non-empty string")
        if status is not None and (type(status) is not int or not 100 <= status <= 599):
            raise ConfigurationError("scripted fault status must be an HTTP status integer")
        if retry is not None and (
            isinstance(retry, bool)
            or not isinstance(retry, int | float)
            or not math.isfinite(retry)
            or retry < 0
        ):
            raise ConfigurationError("scripted fault retry_after must be finite and non-negative")
        return cls(
            classification,
            message,
            status,
            retry,
            freeze_mapping(
                {
                    key: item
                    for key, item in value.items()
                    if key not in {"classification", "message", "status_code", "retry_after"}
                },
                "fault extras",
                error_cls=ConfigurationError,
            ),
        )

    def error(self) -> BackendError:
        return BackendError(
            self.message,
            classification=self.classification,
            status_code=self.status_code,
            retry_after=self.retry_after,
        )
