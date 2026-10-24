
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import Any

from .errors import InvalidRequestError
from .validation import immutable_mapping as _immutable_mapping
from .validation import require_decimal, require_non_negative_int, require_string_mapping


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0

    def __post_init__(self) -> None:
        require_non_negative_int(
            self.input_tokens,
            "input_tokens",
            error_cls=InvalidRequestError,
        )
        require_non_negative_int(
            self.output_tokens,
            "output_tokens",
            error_cls=InvalidRequestError,
        )
        require_non_negative_int(
            self.cached_input_tokens,
            "cached_input_tokens",
            error_cls=InvalidRequestError,
        )
        require_non_negative_int(
            self.cache_write_input_tokens,
            "cache_write_input_tokens",
            error_cls=InvalidRequestError,
        )

    def __add__(self, other: object) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            cache_write_input_tokens=self.cache_write_input_tokens + other.cache_write_input_tokens,
        )


@dataclass(frozen=True, slots=True)
class CompletionItem:
    content: str
    usage: Usage = field(default_factory=Usage)
    cost: Decimal = Decimal("0")
    model_names: tuple[str, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.content, str):
            raise InvalidRequestError("content must be a string")
        if not isinstance(self.usage, Usage):
            raise InvalidRequestError("usage must be a Usage instance")
        require_decimal(self.cost, "cost", error_cls=InvalidRequestError)
        if self.cost < 0:
            raise InvalidRequestError("cost must be non-negative")
        model_names = tuple(self.model_names)
        for name in model_names:
            if not isinstance(name, str) or not name:
                raise InvalidRequestError("model_names must contain non-empty strings")
        object.__setattr__(self, "model_names", model_names)
        require_string_mapping(self.metadata, "metadata", error_cls=InvalidRequestError)
        object.__setattr__(self, "metadata", _immutable_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class CompletionResponse:
    content: str | None
    items: Mapping[str, CompletionItem] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)
    cost: Decimal = Decimal("0")
    model_names: tuple[str, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.content is not None and not isinstance(self.content, str):
            raise InvalidRequestError("content must be a string or None")
        if not isinstance(self.items, Mapping):
            raise InvalidRequestError("items must be a mapping")
        items = dict(self.items)
        for key, item in items.items():
            if not isinstance(key, str) or not key:
                raise InvalidRequestError("items keys must be non-empty strings")
            if not isinstance(item, CompletionItem):
                raise InvalidRequestError("items values must be CompletionItem instances")
        object.__setattr__(self, "items", MappingProxyType(items))
        if not isinstance(self.usage, Usage):
            raise InvalidRequestError("usage must be a Usage instance")
        require_decimal(self.cost, "cost", error_cls=InvalidRequestError)
        if self.cost < 0:
            raise InvalidRequestError("cost must be non-negative")
        model_names = tuple(self.model_names)
        for name in model_names:
            if not isinstance(name, str) or not name:
                raise InvalidRequestError("model_names must contain non-empty strings")
        object.__setattr__(self, "model_names", model_names)
        require_string_mapping(self.metadata, "metadata", error_cls=InvalidRequestError)
        object.__setattr__(self, "metadata", _immutable_mapping(self.metadata))
