
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from lmpool.config import PoolConfig, load_pool_config
from lmpool.errors import ConfigurationError
from lmpool.validation import expect_mapping, expect_sequence, require_positive_int, required_string
from lmpool_runs.compilers import (
    CompiledJob,
    IdentityJobProjections,
    InlineDocumentResolution,
    JobKindDescriptor,
)
from lmpool_runs.declarative import DeclarativeJobSpec
from lmpool_runs.envelope import CompilerIdentity
from lmpool_runs.job_schema import pool_selector_schema
from lmpool_runs.resolution import JobSourceResolver
from lmpool_runs.views import RunResult, WorkStatus

from lmpool_adjudication.generation import (
    GenerationPrompt,
    GenerationResult,
    GenerationSpec,
    Generator,
    PreparedGeneration,
    prepare_generation,
)
from lmpool_adjudication.models import ModelIdentity

from .compiler import _pool_kind_identity, _validate_revision_kind
from .configuration import REQUEST_FIELDS, job_request, job_request_schema


def _spec(job: Mapping[str, Any], config: PoolConfig) -> GenerationSpec:
    prompts = []
    for raw in expect_sequence(job.get("prompts"), "prompts", error_cls=ConfigurationError):
        value = expect_mapping(raw, "prompt", error_cls=ConfigurationError)
        prompts.append(
            GenerationPrompt(
                required_string(value.get("id"), "prompt.id", error_cls=ConfigurationError),
                required_string(
                    value.get("content"), "prompt.content", error_cls=ConfigurationError
                ),
                {key: item for key, item in value.items() if key not in {"id", "content"}},
            )
        )
    models = {model.name: model for model in config.models}
    generators = []
    for raw in expect_sequence(job.get("generators"), "generators", error_cls=ConfigurationError):
        value = expect_mapping(raw, "generator", error_cls=ConfigurationError)
        name = required_string(value.get("model"), "generator.model", error_cls=ConfigurationError)
        model = models.get(name)
        if model is None:
            raise ConfigurationError(f"generator references unknown pool model: {name}")
        generators.append(
            Generator(
                required_string(value.get("id"), "generator.id", error_cls=ConfigurationError),
                name,
                ModelIdentity(model.provider, model.model),
                {key: item for key, item in value.items() if key not in {"id", "model"}},
            )
        )
    return GenerationSpec(
        tuple(prompts),
        tuple(generators),
        job.get("samples_per_prompt", 1),
        job.get("instructions", "Answer the supplied prompt."),
        cast(int, job_request(job, fallback=1024).max_output_tokens),
        {
            key: value
            for key, value in job.items()
            if key
            not in {
                "prompts",
                "generators",
                "samples_per_prompt",
                "instructions",
                "max_output_tokens",
            }
        },
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _CompiledGeneration(CompiledJob):
    prepared: PreparedGeneration


class CandidateGenerationCompiler(IdentityJobProjections, InlineDocumentResolution):
    kind = "candidate_generation"
    identity = CompilerIdentity(name="lmpool.candidate_generation", contract_version=2)

    def validate_defaults(self, job: Mapping[str, Any]) -> None:
        if "samples_per_prompt" in job:
            require_positive_int(
                job["samples_per_prompt"], "samples_per_prompt", error_cls=ConfigurationError
            )
        if "instructions" in job:
            required_string(job["instructions"], "instructions", error_cls=ConfigurationError)

    def descriptor(self) -> JobKindDescriptor:
        from lmpool_adjudication.runs.graph_inputs import GENERATION_RESULT_SCHEMA

        return JobKindDescriptor(
            kind=self.kind,
            title="Candidate generation",
            description="Generate pinned prompt/model/sample slots with accepted-output lineage.",
            request_fields=REQUEST_FIELDS,
            configuration_fields=("samples_per_prompt", "instructions"),
            config_schema={
                "type": "object",
                "required": ["name", "kind", "pool", "job"],
                "properties": {
                    "kind": {"const": self.kind},
                    "pool": pool_selector_schema(),
                    "job": {
                        "type": "object",
                        "required": ["prompts", "generators"],
                        "properties": {
                            "request": job_request_schema(fallback=1024),
                            "max_output_tokens": False,
                            "samples_per_prompt": {"type": "integer", "minimum": 1, "default": 1},
                            "instructions": {
                                "type": "string",
                                "minLength": 1,
                                "default": "Answer the supplied prompt.",
                            },
                        },
                        "additionalProperties": True,
                    },
                },
                "additionalProperties": True,
            },
            output_ports={"result": GENERATION_RESULT_SCHEMA},
            capabilities=("validated_output", "candidate_lineage", "graph_job"),
        )

    def resolve_job(
        self, job: Mapping[str, Any], *, spec: DeclarativeJobSpec, resolver: JobSourceResolver
    ) -> Mapping[str, Any]:
        return dict(job)

    def compile_graph_node(
        self, spec: DeclarativeJobSpec, inputs: Mapping[str, CompiledJob]
    ) -> CompiledJob:
        from dataclasses import replace

        from lmpool_adjudication.runs.graph_inputs import GENERATION_RESULT_SCHEMA

        if inputs:
            raise ConfigurationError("candidate generation graph nodes do not accept inputs")
        return replace(self.compile(spec), output_schema=GENERATION_RESULT_SCHEMA)

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob:
        config = spec.compile_pool_config
        if config is None:
            if spec.pool_path is None:
                raise ConfigurationError("candidate generation requires a pool configuration")
            config = load_pool_config(spec.pool_path)
        prepared = prepare_generation(_spec(spec.job, config))
        return _CompiledGeneration(
            prepared=prepared,
            request=job_request(spec.job, fallback=1024).apply(prepared.request),
            validator=prepared.validator,
            validator_id="lmpool.candidate_generation.nonempty:1",
            semantic_identity={
                "job": dict(spec.job),
                **_pool_kind_identity(config),
                "generators": [
                    {
                        "id": value.id,
                        "pool_model": value.pool_model,
                        "identity": {
                            "provider": value.identity.provider,
                            "model": value.identity.model,
                        },
                    }
                    for value in prepared.spec.generators
                ],
            },
        )

    def project_compiled_result(self, compiled: CompiledJob, result: object) -> Mapping[str, Any]:
        if not isinstance(compiled, _CompiledGeneration) or not isinstance(result, RunResult):
            raise ConfigurationError(
                "generation projection requires its compiled manifest and RunResult"
            )
        prepared = compiled.prepared
        parts = {part.part_id: part for part in result.parts}
        generated = []
        for part_id, output in result.items.items():
            slot = prepared.slot(part_id)
            evidence = tuple(
                unit
                for unit in result.work_units
                if unit.part_id == part_id and unit.status is WorkStatus.SUCCEEDED
            )
            part = parts.get(part_id)
            if (
                part is None
                or part.status is not WorkStatus.SUCCEEDED
                or part.output != output
                or len(evidence) != 1
                or evidence[0].output != output
                or evidence[0].provider != slot.generator.identity.provider
                or not evidence[0].model_name
            ):
                raise ConfigurationError(
                    f"accepted candidate {part_id!r} lacks consistent durable provenance"
                )
            actual_model = evidence[0].model_name
            if actual_model is None:
                raise ConfigurationError("accepted candidate lacks an actual response model")
            generated.append(
                prepared.decode(
                    part_id,
                    output,
                    actual_model_name=actual_model,
                    source_run_id=result.run_id,
                    source_output_revision=part.output_revision,
                )
            )
        summary = GenerationResult(prepared.slots, tuple(generated))
        return {
            "run_id": result.run_id,
            "status": result.status.value,
            "complete": summary.complete,
            "slot_ids": [slot.id for slot in summary.slots],
            "missing_slot_ids": list(summary.missing_slot_ids),
            "candidates": [value.document() for value in summary.generated],
            "failures": result.failures,
            **(
                {
                    "acceptance": result.acceptance.document(),
                    "exclusions": [value.document() for value in result.exclusions],
                    "excluded_slot_ids": [value.part_id for value in result.exclusions],
                }
                if result.acceptance is not None
                else {}
            ),
        }

    def project_compiled_part_result(
        self, compiled: CompiledJob, result: object, part_id: str
    ) -> object:
        value = self.project_compiled_result(compiled, result)
        candidate = next(
            (candidate for candidate in value["candidates"] if candidate["id"] == part_id), None
        )
        if candidate is None:
            raise ConfigurationError(f"missing generated candidate: {part_id!r}")
        return candidate

    def validate_pool_revision(self, compiled: CompiledJob, config: PoolConfig) -> None:
        if not isinstance(compiled, _CompiledGeneration):
            raise ConfigurationError(
                "candidate generation requires its original generator identities"
            )
        _validate_revision_kind(compiled, config)
        identities = {
            model.name: ModelIdentity(model.provider, model.model) for model in config.models
        }
        for generator in compiled.prepared.spec.generators:
            if identities.get(generator.pool_model) != generator.identity:
                raise ConfigurationError(
                    "rerun cannot change generator identities; submit a new job"
                )
