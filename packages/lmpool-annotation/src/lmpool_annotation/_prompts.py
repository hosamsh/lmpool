
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lmpool.errors import ConfigurationError
from lmpool.request import Message
from lmpool.validation import freeze_mapping as _freeze_mapping_impl
from lmpool.validation import mutable_json as _mutable_json
from lmpool.validation import require_non_empty_string as _validate_non_empty_string_impl

from lmpool_annotation._tasks import AnnotationTask

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful annotation model. Follow the task definitions exactly and return "
    "only valid JSON."
)
DEFAULT_OUTPUT_INSTRUCTIONS = (
    'Return only a JSON object with a "records" array. Each item in "records" must '
    'include "id" and "annotations". The annotations object must contain every requested '
    "output field. Do not include markdown, comments, or explanatory prose."
)


class PromptConfigError(ConfigurationError):
    pass


@dataclass(frozen=True, slots=True)
class AnnotationPromptProfile:
    system: str = DEFAULT_SYSTEM_PROMPT
    data_context: Sequence[str] = field(default_factory=tuple)
    rules: Sequence[str] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "system": {"type": "string", "minLength": 1, "default": DEFAULT_SYSTEM_PROMPT},
                "data_context": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "default": [],
                },
                "rules": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "default": [],
                },
                "metadata": {"type": "object"},
                "extensions": {"type": "object"},
            },
        }

    def __post_init__(self) -> None:
        _validate_non_empty_string(self.system, "system")
        for name in ("data_context", "rules"):
            raw = getattr(self, name)
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
                raise PromptConfigError(f"{name} must be a sequence of non-empty strings")
            values = tuple(raw)
            for value in values:
                _validate_non_empty_string(value, f"{name} item")
            object.__setattr__(self, name, values)
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata, "metadata"))
        object.__setattr__(self, "extra", _freeze_mapping(self.extra, "extra"))


@dataclass(frozen=True, slots=True)
class PromptRenderer:
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    output_instructions: str = DEFAULT_OUTPUT_INSTRUCTIONS
    metadata: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)
    profile: AnnotationPromptProfile | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_string(self.system_prompt, "system_prompt")
        _validate_non_empty_string(self.output_instructions, "output_instructions")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata, "metadata"))
        object.__setattr__(self, "extra", _freeze_mapping(self.extra, "extra"))

    def render_run_messages(self, *, tasks: Sequence[AnnotationTask]) -> tuple[Message, ...]:
        normalized_tasks = _normalize_tasks(tasks)
        profile = self.profile or AnnotationPromptProfile(system=self.system_prompt)
        user_sections = []
        if profile.data_context:
            user_sections.append(_section("Data context", "\n".join(profile.data_context)))
        if profile.rules:
            user_sections.append(_section("Rules", "\n".join(profile.rules)))
        user_sections.extend(
            [
                _section("Tasks", _json_dump([task.to_prompt_dict() for task in normalized_tasks])),
                _section(
                    "Input",
                    "Each request part is one JSON annotation batch. Annotate every record ID.",
                ),
                _section("Output", self.output_instructions),
            ]
        )
        return (
            Message.system(profile.system),
            Message.user("\n\n".join(user_sections)),
        )


def _normalize_tasks(tasks: Sequence[AnnotationTask]) -> tuple[AnnotationTask, ...]:
    if not isinstance(tasks, Sequence):
        raise PromptConfigError("tasks must be a sequence")
    normalized = tuple(tasks)
    if not normalized:
        raise PromptConfigError("tasks must not be empty")
    for task in normalized:
        if not isinstance(task, AnnotationTask):
            raise PromptConfigError("tasks must contain only AnnotationTask instances")
    return normalized


def _section(title: str, body: str) -> str:
    return f"{title}:\n{body}"


def _json_dump(value: object) -> str:
    return json.dumps(_mutable_json(value), indent=2, sort_keys=True)


def _validate_non_empty_string(value: object, path: str) -> None:
    _validate_non_empty_string_impl(value, path, error_cls=PromptConfigError)


def _freeze_mapping(value: Mapping[str, Any], path: str) -> Mapping[str, Any]:
    return _freeze_mapping_impl(value, path, error_cls=PromptConfigError)
