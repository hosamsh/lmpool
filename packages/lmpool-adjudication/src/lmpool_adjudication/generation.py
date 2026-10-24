
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from lmpool.errors import ConfigurationError
from lmpool.request import CompletionRequest, Message, Part
from lmpool.response import CompletionResponse
from lmpool.serialization import canonical_hash, json_value
from lmpool.validation import (
    expect_mapping,
    expect_sequence,
    freeze_mapping,
    require_non_empty_string,
    require_non_negative_int,
    require_positive_int,
    required_string,
)

from .models import Candidate, ModelIdentity

if TYPE_CHECKING:
    from lmpool.pool import OnlinePool


def _text(value: object, name: str) -> None:
    require_non_empty_string(value, name, error_cls=ConfigurationError)
    if isinstance(value, str) and not value.strip():
        raise ConfigurationError(f"{name} must contain non-whitespace text")


def _freeze_metadata(instance: Any) -> None:
    object.__setattr__(
        instance,
        "metadata",
        freeze_mapping(instance.metadata, "metadata", error_cls=ConfigurationError),
    )


@dataclass(frozen=True, slots=True)
class GenerationPrompt:
    id: str
    content: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.id, "prompt.id")
        _text(self.content, "prompt.content")
        _freeze_metadata(self)


@dataclass(frozen=True, slots=True)
class Generator:
    id: str
    pool_model: str
    identity: ModelIdentity
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.id, "generator.id")
        _text(self.pool_model, "generator.pool_model")
        if not isinstance(self.identity, ModelIdentity):
            raise ConfigurationError("generator.identity must be a ModelIdentity")
        _freeze_metadata(self)


@dataclass(frozen=True, slots=True)
class GenerationSpec:
    prompts: tuple[GenerationPrompt, ...]
    generators: tuple[Generator, ...]
    samples_per_prompt: int = 1
    instructions: str = "Answer the supplied prompt."
    max_output_tokens: int = 1024
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, kind in (("prompts", GenerationPrompt), ("generators", Generator)):
            values = tuple(getattr(self, name))
            if not values or any(not isinstance(value, kind) for value in values):
                raise ConfigurationError(f"{name} must contain {kind.__name__} values")
            if len({value.id for value in values}) != len(values):
                raise ConfigurationError(f"{name} ids must be unique")
            object.__setattr__(self, name, values)
        if len({generator.identity for generator in self.generators}) != len(self.generators):
            raise ConfigurationError("generators must use distinct provider/model identities")
        require_positive_int(
            self.samples_per_prompt, "samples_per_prompt", error_cls=ConfigurationError
        )
        require_positive_int(
            self.max_output_tokens, "max_output_tokens", error_cls=ConfigurationError
        )
        _text(self.instructions, "instructions")
        _freeze_metadata(self)


@dataclass(frozen=True, slots=True)
class GenerationSlot:
    prompt: GenerationPrompt
    generator: Generator
    sample_index: int
    instructions: str

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, GenerationPrompt) or not isinstance(
            self.generator, Generator
        ):
            raise ConfigurationError("generation slot requires a prompt and generator")
        require_non_negative_int(self.sample_index, "sample_index", error_cls=ConfigurationError)
        _text(self.instructions, "instructions")

    @property
    def prompt_fingerprint(self) -> str:
        return canonical_hash({"instructions": self.instructions, "content": self.prompt.content})

    @property
    def id(self) -> str:
        return canonical_hash(
            [
                "lmpool.generation.slot:1",
                self.prompt.id,
                self.prompt_fingerprint,
                self.generator.id,
                self.generator.pool_model,
                self.generator.identity,
                self.sample_index,
            ]
        )


@dataclass(frozen=True, slots=True)
class GenerationLineage:
    slot: GenerationSlot
    generation_fingerprint: str
    actual_response_model: str
    content_fingerprint: str
    source_run_id: str | None = None
    source_output_revision: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.slot, GenerationSlot):
            raise ConfigurationError("lineage.slot must be a GenerationSlot")
        for name in ("generation_fingerprint", "actual_response_model", "content_fingerprint"):
            _text(getattr(self, name), name)
        if (self.source_run_id is None) != (self.source_output_revision is None):
            raise ConfigurationError("source run id and output revision must be recorded together")
        if self.source_run_id is not None:
            _text(self.source_run_id, "source_run_id")
            require_positive_int(
                self.source_output_revision, "source_output_revision", error_cls=ConfigurationError
            )
        _freeze_metadata(self)

    def document(self) -> Mapping[str, Any]:
        return {
            "version": 1,
            "slot_id": self.slot.id,
            "prompt": json_value(self.slot.prompt),
            "generator": json_value(self.slot.generator),
            "sample_index": self.slot.sample_index,
            "instructions": self.slot.instructions,
            "prompt_fingerprint": self.slot.prompt_fingerprint,
            "generation_fingerprint": self.generation_fingerprint,
            "actual_response_model": self.actual_response_model,
            "content_fingerprint": self.content_fingerprint,
            "source_run_id": self.source_run_id,
            "source_output_revision": self.source_output_revision,
            "metadata": json_value(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class GeneratedCandidate:
    content: str
    lineage: GenerationLineage
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.content, "generated content")
        if not isinstance(self.lineage, GenerationLineage):
            raise ConfigurationError("generated candidate requires GenerationLineage")
        if canonical_hash(self.content) != self.lineage.content_fingerprint:
            raise ConfigurationError("accepted content does not match generation lineage")
        _freeze_metadata(self)

    @property
    def candidate(self) -> Candidate:
        return Candidate(
            self.lineage.slot.id,
            self.content,
            self.lineage.slot.generator.identity,
            {"generation": self.lineage.document(), "generation_metadata": self.metadata},
        )

    def document(self) -> Mapping[str, Any]:
        candidate = self.candidate
        return {
            **dict(candidate.metadata),
            "id": candidate.id,
            "content": candidate.content,
            "origin": json_value(candidate.origin),
        }


@dataclass(frozen=True, slots=True)
class GenerationResult:
    slots: tuple[GenerationSlot, ...]
    generated: tuple[GeneratedCandidate, ...]

    def __post_init__(self) -> None:
        slots, generated = tuple(self.slots), tuple(self.generated)
        if not slots or any(not isinstance(slot, GenerationSlot) for slot in slots):
            raise ConfigurationError("generation result requires declared slots")
        if len({slot.id for slot in slots}) != len(slots):
            raise ConfigurationError("generation slots must be unique")
        known = {slot.id: slot for slot in slots}
        seen: set[str] = set()
        for value in generated:
            if (
                not isinstance(value, GeneratedCandidate)
                or known.get(value.lineage.slot.id) != value.lineage.slot
            ):
                raise ConfigurationError("generated candidate does not belong to the slot manifest")
            if value.lineage.slot.id in seen:
                raise ConfigurationError("duplicate generated candidate")
            seen.add(value.lineage.slot.id)
        object.__setattr__(self, "slots", slots)
        object.__setattr__(self, "generated", generated)
        if len({value.lineage.generation_fingerprint for value in generated}) > 1:
            raise ConfigurationError(
                "generated candidates must share one frozen generation definition"
            )

    @property
    def missing_slot_ids(self) -> tuple[str, ...]:
        accepted = {value.lineage.slot.id for value in self.generated}
        return tuple(slot.id for slot in self.slots if slot.id not in accepted)

    @property
    def complete(self) -> bool:
        return not self.missing_slot_ids

    def candidates_for_prompt(self, prompt_id: str) -> tuple[Candidate, ...]:
        slots = tuple(slot for slot in self.slots if slot.prompt.id == prompt_id)
        if not slots:
            raise ConfigurationError(f"unknown generation prompt: {prompt_id!r}")
        values = {value.lineage.slot.id: value.candidate for value in self.generated}
        if any(slot.id not in values for slot in slots):
            raise ConfigurationError("cannot judge an incomplete generation grid for this prompt")
        return tuple(values[slot.id] for slot in slots)


@dataclass(frozen=True, slots=True)
class PreparedGeneration:
    spec: GenerationSpec
    slots: tuple[GenerationSlot, ...]
    request: CompletionRequest

    def slot(self, part_id: str | None) -> GenerationSlot:
        value = next((slot for slot in self.slots if slot.id == part_id), None)
        if value is None:
            raise ConfigurationError(f"unknown generation slot: {part_id!r}")
        return value

    def validator(self, part_id: str | None, output: str) -> str | None:
        self.slot(part_id)
        _text(output, "generated content")
        return None

    def decode(
        self,
        part_id: str,
        output: str,
        *,
        actual_model_name: str,
        source_run_id: str | None = None,
        source_output_revision: int | None = None,
    ) -> GeneratedCandidate:
        self.validator(part_id, output)
        return GeneratedCandidate(
            output,
            GenerationLineage(
                self.slot(part_id),
                canonical_hash(self.spec),
                actual_model_name,
                canonical_hash(output),
                source_run_id,
                source_output_revision,
            ),
            self.spec.metadata,
        )

    def decode_response(self, response: CompletionResponse) -> GenerationResult:
        values = []
        for part_id, item in response.items.items():
            if len(item.model_names) != 1:
                raise ConfigurationError("a generation slot must report one actual response model")
            values.append(self.decode(part_id, item.content, actual_model_name=item.model_names[0]))
        return GenerationResult(self.slots, tuple(values))


def prepare_generation(spec: GenerationSpec) -> PreparedGeneration:
    slots = tuple(
        GenerationSlot(prompt, generator, index, spec.instructions)
        for prompt in spec.prompts
        for generator in spec.generators
        for index in range(spec.samples_per_prompt)
    )
    request = CompletionRequest(
        messages=(Message.system(spec.instructions),),
        parts=tuple(
            Part(
                slot.id,
                slot.prompt.content,
                splittable=False,
                metadata={"requirements": {"allowed_model_names": [slot.generator.pool_model]}},
            )
            for slot in slots
        ),
        splittable=False,
        max_output_tokens=spec.max_output_tokens,
    )
    return PreparedGeneration(spec, slots, request)


async def generate_candidates(pool: OnlinePool, spec: GenerationSpec) -> GenerationResult:
    identities = {model.name: ModelIdentity(model.provider, model.model) for model in pool.models}
    for generator in spec.generators:
        if identities.get(generator.pool_model) != generator.identity:
            raise ConfigurationError(
                f"generator {generator.id!r} does not match its pool model identity"
            )
    prepared = await asyncio.to_thread(prepare_generation, spec)
    response = await pool.complete(prepared.request, validate_result=prepared.validator)
    result = await asyncio.to_thread(prepared.decode_response, response)
    if not result.complete:
        raise ConfigurationError("pool returned an incomplete generation response")
    return result


def parse_generated_candidate(document: Mapping[str, Any]) -> GeneratedCandidate:
    def mapping(value: object, path: str) -> Mapping[str, Any]:
        return expect_mapping(value, path, error_cls=ConfigurationError)

    def text(value: Mapping[str, Any], key: str) -> str:
        return required_string(value.get(key), key, error_cls=ConfigurationError)

    raw = mapping(document.get("generation"), "generation")
    if raw.get("version") != 1 or isinstance(raw.get("version"), bool):
        raise ConfigurationError("unknown generation lineage version")
    prompt, generator = (
        mapping(raw.get("prompt"), "prompt"),
        mapping(raw.get("generator"), "generator"),
    )
    identity = mapping(generator.get("identity"), "generator.identity")
    origin = mapping(document.get("origin"), "origin")

    def unknown(value: Mapping[str, Any], known: set[str]) -> Mapping[str, Any]:
        return {key: item for key, item in value.items() if key not in known}

    extensions = {
        "candidate": unknown(
            document, {"id", "content", "origin", "generation", "generation_metadata"}
        ),
        "lineage": unknown(
            raw,
            {
                "version",
                "slot_id",
                "prompt",
                "generator",
                "sample_index",
                "instructions",
                "prompt_fingerprint",
                "generation_fingerprint",
                "actual_response_model",
                "content_fingerprint",
                "source_run_id",
                "source_output_revision",
                "metadata",
            },
        ),
        "prompt": unknown(prompt, {"id", "content", "metadata"}),
        "generator": unknown(generator, {"id", "pool_model", "identity", "metadata"}),
        "identity": unknown(identity, {"provider", "model"}),
        "origin": unknown(origin, {"provider", "model"}),
    }
    metadata = mapping(raw.get("metadata", {}), "generation.metadata")
    if any(extensions.values()):
        metadata = {"declared": metadata, "export_extensions": extensions}
    sample_index = raw.get("sample_index")
    if isinstance(sample_index, bool) or not isinstance(sample_index, int):
        raise ConfigurationError("sample_index must be a non-negative integer")
    slot = GenerationSlot(
        GenerationPrompt(
            text(prompt, "id"),
            text(prompt, "content"),
            mapping(prompt.get("metadata", {}), "prompt.metadata"),
        ),
        Generator(
            text(generator, "id"),
            text(generator, "pool_model"),
            ModelIdentity(text(identity, "provider"), text(identity, "model")),
            mapping(generator.get("metadata", {}), "generator.metadata"),
        ),
        sample_index,
        text(raw, "instructions"),
    )
    lineage = GenerationLineage(
        slot,
        text(raw, "generation_fingerprint"),
        text(raw, "actual_response_model"),
        text(raw, "content_fingerprint"),
        raw.get("source_run_id"),
        raw.get("source_output_revision"),
        metadata,
    )
    if (
        document.get("id") != slot.id
        or raw.get("slot_id") != slot.id
        or raw.get("prompt_fingerprint") != slot.prompt_fingerprint
        or ModelIdentity(text(origin, "provider"), text(origin, "model")) != slot.generator.identity
    ):
        raise ConfigurationError("exported candidate identity does not match generation lineage")
    return GeneratedCandidate(
        text(document, "content"),
        lineage,
        mapping(document.get("generation_metadata", {}), "generation_metadata"),
    )


def candidates_from_generation_result(
    document: Mapping[str, Any], prompt_id: str
) -> tuple[Candidate, ...]:
    if document.get("complete") is not True or document.get("missing_slot_ids") != []:
        raise ConfigurationError("cannot judge an incomplete durable generation result")
    generated = tuple(
        parse_generated_candidate(expect_mapping(value, "candidate", error_cls=ConfigurationError))
        for value in expect_sequence(
            document.get("candidates"), "candidates", error_cls=ConfigurationError
        )
    )
    expected = tuple(
        required_string(value, "slot_id", error_cls=ConfigurationError)
        for value in expect_sequence(
            document.get("slot_ids"), "slot_ids", error_cls=ConfigurationError
        )
    )
    ids = tuple(value.lineage.slot.id for value in generated)
    if (
        len(set(ids)) != len(ids)
        or len(set(expected)) != len(expected)
        or set(ids) != set(expected)
    ):
        raise ConfigurationError("candidate export does not cover the declared generation slots")
    run_id = document.get("run_id")
    if run_id is not None and any(value.lineage.source_run_id != run_id for value in generated):
        raise ConfigurationError("candidate export mixes source run identities")
    result = GenerationResult(tuple(value.lineage.slot for value in generated), generated)
    return result.candidates_for_prompt(prompt_id)
