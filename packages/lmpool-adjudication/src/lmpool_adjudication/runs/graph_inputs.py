
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Protocol

from lmpool.errors import ConfigurationError
from lmpool.serialization import json_value
from lmpool.validation import expect_mapping, required_string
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


def compile_judging_graph_node(
    compiler: JudgingCompiler, spec: DeclarativeJobSpec, inputs: Mapping[str, CompiledJob]
) -> CompiledJob:
    prompt = spec.job.get("generation_prompt")
    if prompt is None:
        if inputs:
            raise ConfigurationError("judging graph inputs require job.generation_prompt")
        return compiler.compile(spec)
    prompt_id = required_string(prompt, "generation_prompt", error_cls=ConfigurationError)
    if set(inputs) != {"generation"} or not isinstance(inputs["generation"], _CompiledGeneration):
        raise ConfigurationError("judging requires one full generation-result input")
    source = inputs["generation"].prepared
    slots = tuple(slot for slot in source.slots if slot.prompt.id == prompt_id)
    if not slots:
        raise ConfigurationError("generation_prompt references an unknown upstream prompt")
    static = list(spec.job.get("candidates", ()))
    provisional = [
        {
            "id": slot.id,
            "content": f"Pending accepted generation content for {slot.id}",
            "origin": json_value(slot.generator.identity),
        }
        for slot in slots
    ]
    template = compiler.compile(
        replace(spec, job={**spec.job, "candidates": [*provisional, *static]})
    )

    def materialize(values: Mapping[str, Any]) -> Mapping[str, Any]:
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
        graph_input_materializer=materialize,
        graph_input_materializer_id="lmpool.adjudication.generation-input:1",
    )
