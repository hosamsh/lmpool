
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from lmpool.errors import ConfigurationError
from lmpool.request import CompletionRequest, Message, Part
from lmpool.serialization import canonical_hash
from lmpool.validation import expect_sequence, required_string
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
from lmpool_runs.views import RunResult

from lmpool_calibration import (
    CorrectionContext,
    apply_distribution,
    apply_scalar,
    parse_artifact,
)
from lmpool_calibration.corrections import parse_correction_context

from ._shared import mapping, require_pool, resolve_sources, resolved_job

_SOURCE_KEYS = ("artifact",)

_JOB_PROPERTIES: Mapping[str, Any] = {
    "artifact": {"oneOf": [{"type": "string"}, {"type": "object"}]},
    "context": {"type": "object"},
    "scores": {
        "type": "array",
        "items": {
            "type": "object",
            "required": ["id", "value"],
            "properties": {"id": {"type": "string", "minLength": 1}, "value": {"type": "number"}},
        },
    },
    "distributions": {
        "type": "array",
        "items": {
            "type": "object",
            "required": ["id", "value"],
            "properties": {
                "id": {"type": "string", "minLength": 1},
                "value": {"type": "array", "items": {"type": "number"}},
            },
        },
    },
}


def _number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(f"{path} must be a finite number")
    return float(value)


def _apply_inputs(job: Mapping[str, Any]):
    unknown = sorted(str(key) for key in job if key not in _JOB_PROPERTIES)
    if unknown:
        raise ConfigurationError(
            "judge_calibration_apply job has unknown settings: " + ", ".join(unknown)
        )
    artifact = parse_artifact(mapping(job.get("artifact"), "job.artifact"))
    scores = tuple(
        mapping(item, "job.scores[]")
        for item in expect_sequence(
            job.get("scores", ()), "job.scores", error_cls=ConfigurationError
        )
    )
    distributions = tuple(
        mapping(item, "job.distributions[]")
        for item in expect_sequence(
            job.get("distributions", ()), "job.distributions", error_cls=ConfigurationError
        )
    )
    if not scores and not distributions:
        raise ConfigurationError("judge_calibration_apply requires scores or distributions")
    context = parse_correction_context(mapping(job.get("context"), "job.context"))
    return artifact, context, scores, distributions


def _corrected_document(
    artifact: Any,
    context: CorrectionContext,
    scores: Sequence[Mapping[str, Any]],
    distributions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "artifact_fingerprint": artifact.fingerprint,
        "method": artifact.method.value,
        "context": context.document(),
    }
    if scores:
        document["scores"] = [
            {
                "id": required_string(item.get("id"), "score.id", error_cls=ConfigurationError),
                "original": _number(item.get("value"), "score.value"),
                "corrected": apply_scalar(
                    artifact, _number(item.get("value"), "score.value"), context
                ),
            }
            for item in scores
        ]
    if distributions:
        document["distributions"] = [
            {
                "id": required_string(
                    item.get("id"), "distribution.id", error_cls=ConfigurationError
                ),
                "original": _distribution(item),
                "corrected": list(apply_distribution(artifact, _distribution(item), context)),
            }
            for item in distributions
        ]
    return document


def _distribution(item: Mapping[str, Any]) -> list[float]:
    return [
        _number(value, "distribution.value[]")
        for value in expect_sequence(
            item.get("value"), "distribution.value", error_cls=ConfigurationError
        )
    ]


class JudgeCalibrationApplyCompiler(IdentityJobProjections, InlineDocumentResolution):
    kind = "judge_calibration_apply"
    identity = CompilerIdentity(name="lmpool.judge_calibration_apply", contract_version=1)

    def descriptor(self) -> JobKindDescriptor:
        return JobKindDescriptor(
            kind=self.kind,
            title="Judge calibration application",
            description="Apply a fitted correction to inline inputs; no calls, originals kept.",
            config_schema={
                "type": "object",
                "required": ["name", "kind", "pool", "job"],
                "properties": {
                    "kind": {"const": self.kind},
                    "pool": pool_selector_schema(),
                    "job": {
                        "type": "object",
                        "required": ["artifact", "context"],
                        "properties": dict(_JOB_PROPERTIES),
                        "additionalProperties": False,
                    },
                },
                "additionalProperties": True,
            },
            projections=("progress", "result"),
            input_ports={
                "inputs": {
                    "type": "object",
                    "required": ["context"],
                    "properties": {"context": {"type": "object"}},
                    "additionalProperties": True,
                }
            },
            output_ports={"result": {"type": "object"}},
            capabilities=("validated_output", "local_only", "zero_provider_cost", "graph_job"),
        )

    def resolve_job(
        self, job: Mapping[str, Any], *, spec: DeclarativeJobSpec, resolver: JobSourceResolver
    ) -> Mapping[str, Any]:
        return resolve_sources(job, _SOURCE_KEYS, resolver)

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob:
        config = require_pool(spec, self.kind)
        job = resolved_job(spec, _SOURCE_KEYS)
        artifact, context, scores, distributions = _apply_inputs(job)
        identity = canonical_hash(
            {
                "artifact": artifact.fingerprint,
                "context": context.document(),
                "scores": [dict(item) for item in scores],
                "distributions": [dict(item) for item in distributions],
            }
        )

        def validate(_part_id: str | None, _output: str) -> str:
            return json.dumps(
                _corrected_document(artifact, context, scores, distributions), sort_keys=True
            )

        part = Part(id="corrections", content=identity, splittable=False)
        return CompiledJob(
            request=CompletionRequest(
                messages=(
                    Message.system("Local judge-calibration application; no provider call."),
                ),
                parts=(part,),
                splittable=False,
                max_output_tokens=1,
            ),
            validator=validate,
            validator_id="lmpool.judge_calibration_apply.corrections:1",
            local_outputs={"corrections": identity},
            semantic_identity={
                "artifact_fingerprint": artifact.fingerprint,
                "corrections_fingerprint": identity,
                "pool_kind": config.kind.value,
            },
        )

    def compile_graph_node(
        self, spec: DeclarativeJobSpec, inputs: Mapping[str, CompiledJob]
    ) -> CompiledJob:
        if len(inputs) != 1:
            raise ConfigurationError("judge_calibration_apply binds exactly one input")
        binding = next(iter(inputs))
        base_job = dict(spec.job)
        artifact = parse_artifact(mapping(base_job.get("artifact"), "job.artifact"))
        template = self.compile(
            replace(
                spec,
                job={
                    **base_job,
                    "context": artifact.context.document(),
                    "scores": [{"id": "deferred", "value": 0.0}],
                    "distributions": [],
                },
            )
        )

        def materialize(values: Mapping[str, Any]) -> Mapping[str, Any]:
            upstream = mapping(values.get(binding), "application graph input")
            context = mapping(upstream.get("context"), "application input.context")
            return {
                **base_job,
                "context": dict(context),
                "scores": upstream.get("scores", []),
                "distributions": upstream.get("distributions", []),
            }

        return replace(
            template,
            input_schemas={binding: self.descriptor().input_ports["inputs"]},
            graph_input_materializer=materialize,
            graph_input_materializer_id="lmpool.judge_calibration_apply.inputs:1",
        )

    def project_result(self, result: object) -> object:
        if not isinstance(result, RunResult):
            return result
        output = result.items.get("corrections")
        if not isinstance(output, str):
            raise ConfigurationError("judge calibration apply run has no corrections output")
        return json.loads(output)


__all__ = ["JudgeCalibrationApplyCompiler"]
