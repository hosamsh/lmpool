
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from lmpool.errors import ConfigurationError
from lmpool.request import CompletionRequest, Message, Part
from lmpool.serialization import canonical_hash, json_value
from lmpool.validation import expect_sequence
from lmpool_adjudication import JUDGING_RESULT_SCHEMA, parse_ballot_evidence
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

from lmpool_calibration import EvaluationSpec, evaluate_judgments, parse_benchmark
from lmpool_calibration.configuration import configuration_descriptors
from lmpool_calibration.manifest import manifest_from_slots

from ._shared import mapping, require_pool, resolve_sources, resolved_job

_SOURCE_KEYS = ("benchmark", "evidence", "manifest")

_JUDGING_RESULT_SCHEMA = JUDGING_RESULT_SCHEMA

_JOB_PROPERTIES: Mapping[str, Any] = {
    "benchmark": {"oneOf": [{"type": "string"}, {"type": "object"}]},
    "evidence": {"oneOf": [{"type": "string"}, {"type": "array"}]},
    "manifest": {"oneOf": [{"type": "string"}, {"type": "object"}]},
    "split": EvaluationSpec.schema()["properties"]["split"],
    "slices": EvaluationSpec.schema()["properties"]["slices"],
    "resampling": EvaluationSpec.schema()["properties"]["resampling"],
    "judging_context": {"type": "object"},
}


def _evaluation_inputs(job: Mapping[str, Any]):
    unknown = sorted(str(key) for key in job if key not in _JOB_PROPERTIES)
    if unknown:
        raise ConfigurationError(
            "judge_calibration_evaluation job has unknown settings: " + ", ".join(unknown)
        )
    benchmark = parse_benchmark(mapping(job.get("benchmark"), "job.benchmark"))
    evidence_documents = tuple(
        mapping(document, "job.evidence[]")
        for document in expect_sequence(
            job.get("evidence", ()), "job.evidence", error_cls=ConfigurationError
        )
    )
    evidence = tuple(parse_ballot_evidence(document) for document in evidence_documents)
    evaluation_spec = EvaluationSpec.from_mapping(
        {key: job[key] for key in ("split", "slices", "manifest", "resampling") if key in job}
    )
    return benchmark, evidence_documents, evidence, evaluation_spec


class JudgeCalibrationEvaluationCompiler(IdentityJobProjections, InlineDocumentResolution):
    kind = "judge_calibration_evaluation"
    configuration_descriptors = configuration_descriptors()
    identity = CompilerIdentity(name="lmpool.judge_calibration_evaluation", contract_version=2)

    def validate_defaults(self, job: Mapping[str, Any]) -> None:
        EvaluationSpec.from_mapping(
            {key: job[key] for key in ("split", "slices", "resampling") if key in job}
        )
        EvaluationSpec.from_mapping(job)

    def descriptor(self) -> JobKindDescriptor:
        return JobKindDescriptor(
            kind=self.kind,
            title="Judge calibration evaluation",
            description="Measure a captured judge protocol against human references; no calls.",
            configuration_fields=("split", "slices", "resampling"),
            config_schema={
                "type": "object",
                "required": ["name", "kind", "pool", "job"],
                "properties": {
                    "kind": {"const": self.kind},
                    "pool": pool_selector_schema(),
                    "job": {
                        "type": "object",
                        "required": ["benchmark"],
                        "properties": dict(_JOB_PROPERTIES),
                        "additionalProperties": False,
                    },
                },
                "additionalProperties": True,
            },
            projections=("progress", "result"),
            input_ports={"judging": _JUDGING_RESULT_SCHEMA},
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
        benchmark, evidence_documents, evidence, evaluation_spec = _evaluation_inputs(job)
        identity = canonical_hash(
            {
                "benchmark": benchmark.fingerprint,
                "evidence": [json_value(document) for document in evidence_documents],
                "spec": evaluation_spec.document(),
            }
        )

        def validate(_part_id: str | None, _output: str) -> str:
            report = evaluate_judgments(benchmark, evidence, evaluation_spec)
            return json.dumps(report.document(), sort_keys=True)

        part = Part(id="report", content=identity, splittable=False)
        return CompiledJob(
            request=CompletionRequest(
                messages=(Message.system("Local judge-calibration evaluation; no provider call."),),
                parts=(part,),
                splittable=False,
                max_output_tokens=1,
            ),
            validator=validate,
            validator_id="lmpool.judge_calibration_evaluation.report:1",
            local_outputs={"report": identity},
            semantic_identity={
                "benchmark_fingerprint": benchmark.fingerprint,
                "evidence_fingerprint": canonical_hash(
                    [json_value(document) for document in evidence_documents]
                ),
                "evaluation_spec": evaluation_spec.document(),
                "pool_kind": config.kind.value,
            },
        )

    def project_result(self, result: object) -> object:
        if not isinstance(result, RunResult):
            return result
        output = result.items.get("report")
        if not isinstance(output, str):
            raise ConfigurationError("judge calibration evaluation run has no report output")
        return json.loads(output)

    def compile_graph_node(
        self, spec: DeclarativeJobSpec, inputs: Mapping[str, CompiledJob]
    ) -> CompiledJob:
        if len(inputs) != 1:
            raise ConfigurationError(
                "judge_calibration_evaluation graph node binds exactly one judging input"
            )
        binding = next(iter(inputs))
        base_job = dict(spec.job)
        template = self.compile(replace(spec, job={**base_job, "evidence": []}))

        def materialize(values: Mapping[str, Any]) -> Mapping[str, Any]:
            judging = mapping(values.get(binding), f"{binding} input")
            ballots = judging.get("ballots")
            if not isinstance(ballots, list):
                raise ConfigurationError("judging input must provide the full ballot list")
            benchmark = parse_benchmark(mapping(base_job.get("benchmark"), "job.benchmark"))
            slots = expect_sequence(
                judging.get("expected_slots"),
                "judging.expected_slots",
                error_cls=ConfigurationError,
            )
            manifest = manifest_from_slots(
                benchmark, tuple(mapping(slot, "expected_slot") for slot in slots)
            )
            return {
                **base_job,
                "evidence": list(ballots),
                "manifest": manifest.document(),
                "judging_context": {
                    key: value for key, value in judging.items() if key != "ballots"
                },
            }

        return replace(
            template,
            input_schemas={binding: _JUDGING_RESULT_SCHEMA},
            graph_input_materializer=materialize,
            graph_input_materializer_id="lmpool.judge_calibration_evaluation.judging-input:1",
        )


__all__ = ["JudgeCalibrationEvaluationCompiler"]
