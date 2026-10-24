
from __future__ import annotations

import logging
from collections.abc import Mapping, MutableMapping
from typing import Any, cast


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


logging.getLogger(__name__.split(".")[0]).addHandler(logging.NullHandler())


def get_logger(
    component: str,
    context: Mapping[str, Any] | None = None,
) -> ContextLoggerAdapter:
    root = __name__.split(".")[0]
    logger = logging.getLogger(f"{root}.{component}")
    return ContextLoggerAdapter(logger, dict(context or {}))


__all__ = ["ContextLoggerAdapter", "get_logger"]
