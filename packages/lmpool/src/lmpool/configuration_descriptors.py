
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from .errors import ConfigurationError
from .validation import freeze_mapping, require_positive_int, required_string

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class ConfigurationDescriptor(Generic[T]):
    name: str
    owner: str
    version: int
    schema: Mapping[str, Any]
    load: Callable[[object], T] = field(repr=False, compare=False)
    dump: Callable[[T], Mapping[str, Any]] = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or re.fullmatch(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*", self.name) is None
        ):
            raise ConfigurationError(
                "helper configuration name must be a dotted lowercase identifier"
            )
        required_string(self.owner, "configuration owner", error_cls=ConfigurationError)
        require_positive_int(self.version, "configuration version", error_cls=ConfigurationError)
        if not callable(self.load) or not callable(self.dump):
            raise ConfigurationError("configuration descriptors require load and dump callbacks")
        object.__setattr__(
            self,
            "schema",
            freeze_mapping(self.schema, "configuration schema", error_cls=ConfigurationError),
        )

    def identity(self) -> dict[str, Any]:
        return {"name": self.name, "owner": self.owner, "version": self.version}
