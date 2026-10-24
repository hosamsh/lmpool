from __future__ import annotations

import logging
from collections.abc import Mapping, MutableMapping
from typing import Any, cast

_PACKAGE_LOGGER_NAME = "lmpool"


class SDKHTTPLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.name.split(".", 1)[0] not in {
            "openai",
            "anthropic",
            "httpx",
            "httpx2",
            "httpcore",
            "httpcore2",
        }


class ContextLoggerAdapter(logging.LoggerAdapter):
    def process(
        self,
        msg: object,
        kwargs: MutableMapping[str, Any],
    ) -> tuple[object, MutableMapping[str, Any]]:
        extra: dict[str, Any] = dict(cast(Mapping[str, Any], self.extra))
        call_extra = kwargs.get("extra")
        if isinstance(call_extra, Mapping):
            extra.update(dict(call_extra))
        kwargs["extra"] = extra
        return msg, kwargs


logging.getLogger(_PACKAGE_LOGGER_NAME).addHandler(logging.NullHandler())


def get_logger(
    component: str,
    context: Mapping[str, Any] | None = None,
) -> ContextLoggerAdapter:
    logger = logging.getLogger(f"{_PACKAGE_LOGGER_NAME}.{component}")
    return ContextLoggerAdapter(logger, dict(context or {}))


__all__ = ["ContextLoggerAdapter", "SDKHTTPLogFilter", "get_logger"]
