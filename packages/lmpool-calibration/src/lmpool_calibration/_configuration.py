
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, fields
from typing import Any

from lmpool.validation import expect_mapping

from .errors import CalibrationError


def _owned(value: object, owner: type) -> Mapping[str, Any]:
    data = expect_mapping(value, owner.__name__, error_cls=CalibrationError)
    if data.keys() - {item.name for item in fields(owner)}:
        raise CalibrationError(f"{owner.__name__} contains unsupported fields")
    return data


def configuration_schema(owner: type, properties: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        "type": "object",
        "additionalProperties": False,
        "properties": {name: dict(value) for name, value in properties.items()},
        "required": [],
    }
    for item in fields(owner):
        if item.default is not MISSING:
            result["properties"][item.name]["default"] = item.default
        elif item.default_factory is not MISSING:
            result["properties"][item.name]["default"] = item.default_factory()
        else:
            result["required"].append(item.name)
    return result
