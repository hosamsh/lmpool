
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Protocol

from lmpool.errors import ConfigurationError
from lmpool.serialization import json_value
from lmpool.validation import expect_mapping, expect_sequence, required_string
from lmpool_runs.compilers import CompiledJob
from lmpool_runs.declarative import DeclarativeJobSpec

from lmpool_adjudication import candidates_from_generation_result
from lmpool_adjudication.runs.generation import _CompiledGeneration

GENERATION_RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "run_id": {"type": "string"},
        "complete": {"type": "boolean"},
        "candidates": {"type": "array"},
        "slot_ids": {"type": "array"},
        "missing_slot_ids": {"type": "array"},
    },
    "required": ["run_id", "complete", "candidates", "slot_ids", "missing_slot_ids"],
}


class JudgingCompiler(Protocol):
    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob: ...


def _resolve_generation_prompt_ids(
    spec: DeclarativeJobSpec,
    available_prompt_ids: tuple[str, ...],
) -> tuple[str, ...]:
    single = spec.job.get("generation_prompt")
    multi = spec.job.get("generation_prompts")
    if single is not None and multi is not None:
        raise ConfigurationError(
            "judging graph node cannot specify both job.generation_prompt "
            "and job.generation_prompts"
        )
    if single is not None:
        prompt_id = required_string(single, "generation_prompt", error_cls=ConfigurationError)
        if prompt_id not in available_prompt_ids:
            raise ConfigurationError("generation_prompt references an unknown upstream prompt")
        return (prompt_id,)
    if multi is None:
        raise ConfigurationError(
            "judging graph inputs require job.generation_prompt or job.generation_prompts"
        )
    if multi == "*":
        if not available_prompt_ids:
            raise ConfigurationError("upstream generation node has no prompts to judge")
        return available_prompt_ids
    raw_items = expect_sequence(multi, "generation_prompts", error_cls=ConfigurationError)
    if not raw_items:
        raise ConfigurationError("generation_prompts must contain at least one prompt id")
    selected: list[str] = []
    seen: set[str] = set()
    available_set = set(available_prompt_ids)
    for item in raw_items:
        prompt_id = required_string(item, "generation_prompts[]", error_cls=ConfigurationError)
        if prompt_id in seen:
            raise ConfigurationError(
                f"generation_prompts contains duplicate prompt id: {prompt_id!r}"
            )
        if prompt_id not in available_set:
            raise ConfigurationError(
                f"generation_prompts references an unknown upstream prompt: {prompt_id!r}"
            )
        seen.add(prompt_id)
        selected.append(prompt_id)
    return tuple(selected)


def compile_judging_graph_node(
    compiler: JudgingCompiler, spec: DeclarativeJobSpec, inputs: Mapping[str, CompiledJob]
) -> CompiledJob:
    single = spec.job.get("generation_prompt")
    multi = spec.job.get("generation_prompts")
    if single is None and multi is None:
        if inputs:
            raise ConfigurationError(
                "judging graph inputs require job.generation_prompt or job.generation_prompts"
            )
        return compiler.compile(spec)
    if set(inputs) != {"generation"} or not isinstance(inputs["generation"], _CompiledGeneration):
        raise ConfigurationError("judging requires one full generation-result input")
    source = inputs["generation"].prepared
    available_prompts = tuple(dict.fromkeys(slot.prompt.id for slot in source.slots))
    prompt_ids = _resolve_generation_prompt_ids(spec, available_prompts)
    slots_by_prompt = {
        prompt_id: tuple(slot for slot in source.slots if slot.prompt.id == prompt_id)
        for prompt_id in prompt_ids
    }
    static = list(spec.job.get("candidates", ()))
    if len(prompt_ids) > 1 and static:
        raise ConfigurationError(
            "multi-prompt generation judging cannot mix static job.candidates across prompt groups"
        )

    def _provisional_for(prompt_id: str) -> list[dict[str, Any]]:
        return [
            {
                "id": slot.id,
                "content": f"Pending accepted generation content for {slot.id}",
                "origin": json_value(slot.generator.identity),
            }
            for slot in slots_by_prompt[prompt_id]
        ]

    if len(prompt_ids) == 1 and multi is None:
        prompt_id = prompt_ids[0]
        slots = slots_by_prompt[prompt_id]
        provisional = _provisional_for(prompt_id)
        template = compiler.compile(
            replace(spec, job={**spec.job, "candidates": [*provisional, *static]})
        )

        def materialize_single(values: Mapping[str, Any]) -> Mapping[str, Any]:
            document = expect_mapping(
                values.get("generation"), "generation input", error_cls=ConfigurationError
            )
            generated = candidates_from_generation_result(document, prompt_id)
            if {value.id for value in generated} != {slot.id for slot in slots}:
                raise ConfigurationError(
                    "materialized candidates differ from captured generation slots"
                )
            candidates = [
                {
                    **dict(value.metadata),
                    "id": value.id,
                    "content": value.content,
                    "origin": json_value(value.origin),
                }
                for value in generated
            ]
            return {**spec.job, "candidates": [*candidates, *static]}

        return replace(
            template,
            input_schemas={"generation": GENERATION_RESULT_SCHEMA},
            graph_input_materializer=materialize_single,
            graph_input_materializer_id="lmpool.adjudication.generation-input:1",
        )

    provisional_groups = [
        {
            "prompt_id": prompt_id,
            "candidates": [*_provisional_for(prompt_id), *static],
        }
        for prompt_id in prompt_ids
    ]
    flattened_provisional = [
        cand for group in provisional_groups for cand in group["candidates"]
    ]
    template = compiler.compile(
        replace(
            spec,
            job={
                **spec.job,
                "prompt_groups": provisional_groups,
                "candidates": flattened_provisional,
            },
        )
    )

    def materialize_multi(values: Mapping[str, Any]) -> Mapping[str, Any]:
        document = expect_mapping(
            values.get("generation"), "generation input", error_cls=ConfigurationError
        )
        groups: list[dict[str, Any]] = []
        flattened: list[dict[str, Any]] = []
        for prompt_id in prompt_ids:
            generated = candidates_from_generation_result(document, prompt_id)
            expected_ids = {slot.id for slot in slots_by_prompt[prompt_id]}
            if {value.id for value in generated} != expected_ids:
                raise ConfigurationError(
                    f"materialized candidates for prompt {prompt_id!r} "
                    "differ from captured generation slots"
                )
            group_candidates = [
                {
                    **dict(value.metadata),
                    "id": value.id,
                    "content": value.content,
                    "origin": json_value(value.origin),
                }
                for value in generated
            ]
            combined = [*group_candidates, *static]
            groups.append({"prompt_id": prompt_id, "candidates": combined})
            flattened.extend(combined)
        return {
            **spec.job,
            "prompt_groups": groups,
            "candidates": flattened,
        }

    return replace(
        template,
        input_schemas={"generation": GENERATION_RESULT_SCHEMA},
        graph_input_materializer=materialize_multi,
        graph_input_materializer_id="lmpool.adjudication.generation-input:2",
    )
