
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from types import MappingProxyType
from typing import Any, cast


def require_non_empty_string(value: object, field_name: str, *, error_cls: type[Exception]) -> None:
    if not isinstance(value, str) or not value:
        raise error_cls(f"{field_name} must be a non-empty string")


def required_string(value: object, field_name: str, *, error_cls: type[Exception]) -> str:
    if not isinstance(value, str) or not value:
        raise error_cls(f"{field_name} must be a non-empty string")
    return value


def optional_string(value: object, field_name: str, *, error_cls: type[Exception]) -> str | None:
    if value is None:
        return None
    return required_string(value, field_name, error_cls=error_cls)


def require_positive_int(value: object, field_name: str, *, error_cls: type[Exception]) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise error_cls(f"{field_name} must be a positive integer")


def require_optional_positive_int(
    value: object,
    field_name: str,
    *,
    error_cls: type[Exception],
) -> None:
    if value is None:
        return
    require_positive_int(value, field_name, error_cls=error_cls)


def require_non_negative_int(
    value: object,
    field_name: str,
    *,
    error_cls: type[Exception],
) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise error_cls(f"{field_name} must be a non-negative integer")


def require_decimal(value: object, field_name: str, *, error_cls: type[Exception]) -> None:
    if not isinstance(value, Decimal):
        raise error_cls(f"{field_name} must be a Decimal")
    if not value.is_finite():
        raise error_cls(f"{field_name} must be a finite Decimal")


def require_finite_number(
    value: object,
    field_name: str,
    *,
    error_cls: type[Exception],
    minimum: float | None = None,
    exclusive_minimum: float | None = None,
) -> None:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise error_cls(f"{field_name} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise error_cls(f"{field_name} must be a finite number")
    if exclusive_minimum is not None and not value > exclusive_minimum:
        raise error_cls(f"{field_name} must be greater than {exclusive_minimum:g}")
    if minimum is not None and not value >= minimum:
        raise error_cls(f"{field_name} must be at least {minimum:g}")


def require_json_value(value: object, field_name: str, *, error_cls: type[Exception]) -> None:
    if value is None or isinstance(value, bool | str):
        return
    if isinstance(value, int | float):
        require_finite_number(value, field_name, error_cls=error_cls)
        return
    if isinstance(value, Mapping):
        for key, item in cast(Mapping[object, object], value).items():
            if not isinstance(key, str):
                raise error_cls(f"{field_name} keys must be strings")
            require_json_value(item, f"{field_name}.{key}", error_cls=error_cls)
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            require_json_value(item, f"{field_name}[{index}]", error_cls=error_cls)
        return
    raise error_cls(f"{field_name} must be JSON data")




def require_string_mapping(value: object, field_name: str, *, error_cls: type[Exception]) -> None:
    if not isinstance(value, Mapping):
        raise error_cls(f"{field_name} must be a mapping")
    for key in value:
        if not isinstance(key, str):
            raise error_cls(f"{field_name} keys must be strings")


def expect_mapping(value: object, path: str, *, error_cls: type[Exception]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise error_cls(f"{path} must be a mapping")
    mapping = cast(Mapping[object, Any], value)
    validate_mapping_keys(mapping, path, error_cls=error_cls)
    return cast(Mapping[str, Any], mapping)


def expect_sequence(value: object, path: str, *, error_cls: type[Exception]) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise error_cls(f"{path} must be a sequence")
    return cast(Sequence[object], value)


def optional_mapping(value: object, path: str, *, error_cls: type[Exception]) -> Mapping[str, Any]:
    if value is None:
        return {}
    return expect_mapping(value, path, error_cls=error_cls)


def validate_mapping_keys(value: object, path: str, *, error_cls: type[Exception]) -> None:
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        for key, item in mapping.items():
            if not isinstance(key, str):
                raise error_cls(f"{path} keys must be strings")
            validate_mapping_keys(item, f"{path}.{key}", error_cls=error_cls)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, item in enumerate(value):
            validate_mapping_keys(item, f"{path}[{index}]", error_cls=error_cls)




def field(value: object | None, name: str) -> object | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        mapping = cast(Mapping[str, Any], value)
        return mapping.get(name)
    return getattr(value, name, None)


def mutable_json(value: object) -> object:
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return {str(key): mutable_json(item) for key, item in mapping.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [mutable_json(item) for item in value]
    return value


def freeze_value(
    value: object,
    *,
    transform_leaf: Callable[[object], object] | None = None,
) -> object:
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return MappingProxyType(
            {
                str(key): freeze_value(item, transform_leaf=transform_leaf)
                for key, item in mapping.items()
            }
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(freeze_value(item, transform_leaf=transform_leaf) for item in value)
    if transform_leaf is not None:
        return transform_leaf(value)
    return value


def freeze_mapping(
    value: Mapping[str, Any],
    path: str,
    *,
    error_cls: type[Exception],
    transform_leaf: Callable[[object], object] | None = None,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise error_cls(f"{path} must be a mapping")
    validate_mapping_keys(value, path, error_cls=error_cls)
    return cast(Mapping[str, Any], freeze_value(value, transform_leaf=transform_leaf))


def immutable_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(value))


__all__ = [
    "expect_mapping",
    "expect_sequence",
    "field",
    "freeze_mapping",
    "freeze_value",
    "immutable_mapping",
    "mutable_json",
    "optional_mapping",
    "optional_string",
    "require_decimal",
    "require_finite_number",
    "require_json_value",
    "require_non_empty_string",
    "require_non_negative_int",
    "require_optional_positive_int",
    "require_positive_int",
    "require_string_mapping",
    "required_string",
    "validate_mapping_keys",
]
