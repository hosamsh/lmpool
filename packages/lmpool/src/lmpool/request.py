from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

from .errors import InvalidRequestError
from .reduction import ReductionOptions
from .request_options import (
    UNSET,
    ReasoningEffort,
    RequestOptions,
    RequestOutputExpansionOptions,
    RequestPreferenceOptions,
    request_setting,
)
from .structured import ResponseFormat, normalize_response_format
from .validation import immutable_mapping as _immutable_mapping
from .validation import require_non_empty_string, require_string_mapping

MessageRole = Literal["system", "user", "assistant"]
_VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})


def _validate_non_empty_string(value: str, field_name: str) -> None:
    require_non_empty_string(value, field_name, error_cls=InvalidRequestError)


def _validate_metadata(value: Mapping[str, Any], field_name: str) -> None:
    require_string_mapping(value, field_name, error_cls=InvalidRequestError)


@dataclass(frozen=True, slots=True)
class Message:
    role: MessageRole
    content: str

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or self.role not in _VALID_ROLES:
            raise InvalidRequestError("role must be one of: system, user, assistant")
        if not isinstance(self.content, str):
            raise InvalidRequestError("content must be a string")

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str) -> Message:
        return cls(role="assistant", content=content)


@dataclass(frozen=True, slots=True)
class Part:
    id: str
    content: str
    splittable: bool | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    reduction: ReductionOptions | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_string(self.id, "id")
        if not isinstance(self.content, str):
            raise InvalidRequestError("content must be a string")
        if self.splittable is not None and not isinstance(self.splittable, bool):
            raise InvalidRequestError("splittable must be a boolean or None")
        _validate_metadata(self.metadata, "metadata")
        if self.reduction is not None and not isinstance(self.reduction, ReductionOptions):
            raise InvalidRequestError("part.reduction must be ReductionOptions or None")
        object.__setattr__(self, "metadata", _immutable_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class RequestPreferences:
    preferred_model_names: Sequence[str] = cast(Sequence[str], UNSET)
    timeout_seconds: float | None = cast(float | None, UNSET)
    stream_transport: bool = cast(bool, UNSET)
    first_chunk_timeout_seconds: float | None = cast(float | None, UNSET)
    metadata: Mapping[str, Any] = cast(Mapping[str, Any], UNSET)
    options: RequestPreferenceOptions = field(
        init=False, repr=False, compare=False, metadata={"serialize": False}
    )

    def __post_init__(self) -> None:
        supplied: dict[str, Any] = {}
        for name in (
            "preferred_model_names",
            "timeout_seconds",
            "stream_transport",
            "first_chunk_timeout_seconds",
            "metadata",
        ):
            if getattr(self, name) is UNSET:
                object.__setattr__(self, name, request_setting(f"preferences.{name}").default)
            else:
                supplied[name] = getattr(self, name)
            request_setting(f"preferences.{name}").validate(
                getattr(self, name), path=name, error_cls=InvalidRequestError
            )
        names = tuple(self.preferred_model_names)
        object.__setattr__(self, "preferred_model_names", names)
        object.__setattr__(self, "metadata", _immutable_mapping(self.metadata))
        object.__setattr__(self, "options", RequestPreferenceOptions.from_mapping(supplied))


@dataclass(frozen=True, slots=True)
class OutputTokenExpansion:
    enabled: bool = cast(bool, UNSET)
    multiplier: float = cast(float, UNSET)
    max_tokens: int | None = cast(int | None, UNSET)
    max_expansions: int = cast(int, UNSET)
    options: RequestOutputExpansionOptions = field(
        init=False, repr=False, compare=False, metadata={"serialize": False}
    )

    def __post_init__(self) -> None:
        supplied: dict[str, Any] = {}
        for name in ("enabled", "multiplier", "max_tokens", "max_expansions"):
            if getattr(self, name) is UNSET:
                object.__setattr__(
                    self, name, request_setting(f"output_token_expansion.{name}").default
                )
            else:
                supplied[name] = getattr(self, name)
            request_setting(f"output_token_expansion.{name}").validate(
                getattr(self, name), path=name, error_cls=InvalidRequestError
            )
        object.__setattr__(self, "multiplier", float(self.multiplier))
        object.__setattr__(self, "options", RequestOutputExpansionOptions.from_mapping(supplied))


@dataclass(frozen=True, slots=True)
class CompletionRequest:
    messages: Sequence[Message]
    parts: Sequence[Part] = field(default_factory=tuple)
    splittable: bool = False
    response_format: ResponseFormat | None = None
    max_output_tokens: int | None = cast(int | None, UNSET)
    temperature: float | None = cast(float | None, UNSET)
    reasoning_effort: ReasoningEffort | None = cast(ReasoningEffort | None, UNSET)  # noqa: RUF009
    metadata: Mapping[str, Any] = field(default_factory=dict)
    preferences: RequestPreferences = field(default_factory=RequestPreferences)
    output_token_expansion: OutputTokenExpansion = field(default_factory=OutputTokenExpansion)
    reduction: ReductionOptions | None = None
    options: RequestOptions = field(
        init=False, repr=False, compare=False, metadata={"serialize": False}
    )

    def __post_init__(self) -> None:
        if self.reduction is not None and not isinstance(self.reduction, ReductionOptions):
            raise InvalidRequestError("request.reduction must be ReductionOptions or None")
        messages = tuple(self.messages)
        parts = tuple(self.parts)
        for message in messages:
            if not isinstance(message, Message):
                raise InvalidRequestError("messages must contain only Message instances")
        if not isinstance(self.splittable, bool):
            raise InvalidRequestError("splittable must be a boolean")
        _validate_metadata(self.metadata, "metadata")
        seen_part_ids: set[str] = set()
        normalized_parts: list[Part] = []
        for part in parts:
            if not isinstance(part, Part):
                raise InvalidRequestError("parts must contain only Part instances")
            if part.id in seen_part_ids:
                raise InvalidRequestError(f"parts must have unique ids: {part.id!r}")
            seen_part_ids.add(part.id)
            normalized_parts.append(
                replace(
                    part,
                    splittable=self.splittable if part.splittable is None else part.splittable,
                )
            )
        if not messages and not parts:
            raise InvalidRequestError("completion request must include messages or parts")
        response_format = (
            None
            if self.response_format is None
            else normalize_response_format(self.response_format)
        )
        supplied: dict[str, Any] = {}
        for name in ("max_output_tokens", "temperature", "reasoning_effort"):
            if getattr(self, name) is UNSET:
                object.__setattr__(self, name, request_setting(name).default)
            else:
                supplied[name] = getattr(self, name)
            request_setting(name).validate(getattr(self, name), error_cls=InvalidRequestError)
        if not isinstance(self.preferences, RequestPreferences):
            raise InvalidRequestError("preferences must be a RequestPreferences instance")
        if self.preferences.options.supplied_fields:
            supplied["preferences"] = self.preferences.options.to_config_dict()
        if not isinstance(self.output_token_expansion, OutputTokenExpansion):
            raise InvalidRequestError(
                "output_token_expansion must be an OutputTokenExpansion instance"
            )
        if self.output_token_expansion.options.supplied_fields:
            supplied["output_token_expansion"] = (
                self.output_token_expansion.options.to_config_dict()
            )
        object.__setattr__(self, "options", RequestOptions.from_mapping(supplied))
        object.__setattr__(self, "messages", messages)
        object.__setattr__(self, "parts", tuple(normalized_parts))
        object.__setattr__(self, "response_format", response_format)
        object.__setattr__(self, "metadata", _immutable_mapping(self.metadata))

    def with_defaults(self, defaults: RequestOptions) -> CompletionRequest:
        return defaults.overlay(self.options).apply(self)


__all__ = [
    "CompletionRequest",
    "Message",
    "MessageRole",
    "OutputTokenExpansion",
    "Part",
    "RequestPreferences",
]
