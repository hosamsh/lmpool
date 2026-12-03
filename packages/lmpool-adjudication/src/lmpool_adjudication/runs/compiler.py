
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from lmpool.config import PoolConfig, PoolKind, load_pool_config
from lmpool.errors import ConfigurationError
from lmpool.validation import expect_mapping, expect_sequence, required_string
from lmpool_runs.ballots import BallotRecord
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

from lmpool_adjudication import (
    JUDGING_RESULT_SCHEMA,
    PROBABILITY_CONTRACT_SCHEMA,
    AdjudicationSpec,
    Candidate,
    Judge,
    JudgePanel,
    ModelIdentity,
    PreparedAdjudication,
    ProbabilityContract,
    aggregate_adjudication,
    ballot_document,
    expected_slot_document,
    pairwise_targets,
    parse_judge_panel,
    prepare_adjudication,
)
from lmpool_adjudication.runs.configuration import REQUEST_FIELDS, job_request, job_request_schema


def _mapping(value: object, path: str) -> Mapping[str, Any]:
    return expect_mapping(value, path, error_cls=ConfigurationError)


def _string(data: Mapping[str, Any], field: str) -> str:
    return required_string(data.get(field), field, error_cls=ConfigurationError)


def _resolve_panel(job: Mapping[str, Any], resolver: JobSourceResolver) -> Mapping[str, Any]:
    resolved = dict(job)
    if "panel" not in job:
        return resolved
    value = job["panel"]
    if isinstance(value, str):
        if not value.strip():
            raise ConfigurationError("job.panel must be an inline mapping or non-blank path")
        value = resolver.document(value, target="job.panel")
    panel = parse_judge_panel(_mapping(value, "job.panel"))
    resolved["panel"] = panel.document()
    return resolved


def _resolved_job(spec: DeclarativeJobSpec) -> Mapping[str, Any]:
    root = spec.document_path.parent if spec.document_path else Path.cwd()
    return _resolve_panel(spec.job, JobSourceResolver(root))


def _panel_provenance(panel: JudgePanel | None) -> dict[str, Any]:
    return {} if panel is None else {"panel_identity": panel.identity.document()}


def _probability_contract(job: Mapping[str, Any]) -> ProbabilityContract | None:
    raw = job.get("probability")
    if raw is None:
        return None
    return ProbabilityContract.from_document(_mapping(raw, "job.probability"))


def _probability_provenance(contract: ProbabilityContract | None) -> dict[str, Any]:
    return {} if contract is None else {"probability_contract": contract.identity}


def _validate_panel_evidence(panel: JudgePanel | None, payload: Mapping[str, Any]) -> None:
    expected = None if panel is None else panel.identity.document()
    if payload.get("panel_identity") != expected:
        raise ConfigurationError(
            "durable ballot panel identity does not match the captured protocol"
        )


def _validate_probability_evidence(
    contract: ProbabilityContract | None, payload: Mapping[str, Any], *, recused: bool
) -> None:
    stored = payload.get("probability_contract")
    document = payload.get("probability_contract_document")
    carries = stored is not None or document is not None or payload.get("probabilities") is not None
    if contract is None:
        if carries:
            raise ConfigurationError(
                "durable ballot carries probability evidence without a declared contract"
            )
        return
    if recused:
        if carries:
            raise ConfigurationError("recused ballot cannot carry probability evidence")
        return
    if stored != contract.identity or document != contract.document():
        raise ConfigurationError(
            "durable ballot probability contract does not match the captured protocol"
        )
    if payload.get("probabilities") is None:
        raise ConfigurationError("durable ballot is missing required probability evidence")


def _adjudication_spec(job: Mapping[str, Any], config: PoolConfig) -> AdjudicationSpec:
    candidates: list[Candidate] = []
    for raw in expect_sequence(job.get("candidates"), "candidates", error_cls=ConfigurationError):
        value = _mapping(raw, "candidate")
        origin = _mapping(value.get("origin"), "candidate.origin")
        candidates.append(
            Candidate(
                _string(value, "id"),
                _string(value, "content"),
                ModelIdentity(_string(origin, "provider"), _string(origin, "model")),
                {key: item for key, item in value.items() if key not in {"id", "content"}},
            )
        )
    models = {model.name: model for model in config.models}
    judges: list[Judge] = []
    for raw in expect_sequence(job.get("judges"), "judges", error_cls=ConfigurationError):
        value = _mapping(raw, "judge")
        pool_model = _string(value, "model")
        model = models.get(pool_model)
        if model is None:
            raise ConfigurationError(f"judge references unknown pool model: {pool_model}")
        judges.append(
            Judge(
                _string(value, "id"),
                pool_model,
                ModelIdentity(model.provider, model.model),
                value.get("instructions", ""),
                {
                    key: item
                    for key, item in value.items()
                    if key not in {"id", "model", "instructions"}
                },
            )
        )
    return AdjudicationSpec(
        _string(job, "task"),
        tuple(candidates),
        tuple(judges),
        cast(int, job_request(job, fallback=512).max_output_tokens),
        {
            key: item
            for key, item in job.items()
            if key
            not in {
                "task",
                "candidates",
                "prompt_groups",
                "judges",
                "max_output_tokens",
                "panel",
                "probability",
            }
        },
        panel=parse_judge_panel(_mapping(job["panel"], "job.panel")) if "panel" in job else None,
        probability=_probability_contract(job),
    )


def _parse_prompt_groups(
    job: Mapping[str, Any],
) -> tuple[tuple[str, tuple[Mapping[str, Any], ...]], ...]:
    raw_groups = expect_sequence(
        job.get("prompt_groups"), "prompt_groups", error_cls=ConfigurationError
    )
    if not raw_groups:
        raise ConfigurationError("prompt_groups must contain at least one prompt group")
    seen_prompts: set[str] = set()
    parsed: list[tuple[str, tuple[Mapping[str, Any], ...]]] = []
    for raw in raw_groups:
        group = _mapping(raw, "prompt_groups[]")
        prompt_id = _string(group, "prompt_id")
        if prompt_id in seen_prompts:
            raise ConfigurationError(f"duplicate prompt_id in prompt_groups: {prompt_id!r}")
        seen_prompts.add(prompt_id)
        candidates = tuple(
            _mapping(c, f"prompt_groups[{prompt_id}].candidates[]")
            for c in expect_sequence(
                group.get("candidates"),
                f"prompt_groups[{prompt_id}].candidates",
                error_cls=ConfigurationError,
            )
        )
        parsed.append((prompt_id, candidates))
    return tuple(parsed)


def _prepare(
    job: Mapping[str, Any], config: PoolConfig
) -> tuple[PreparedAdjudication, tuple[tuple[str, tuple[str, ...], frozenset[str]], ...]]:
    if "prompt_groups" in job and job["prompt_groups"] is not None:
        groups = _parse_prompt_groups(job)
        all_candidates: list[Mapping[str, Any]] = []
        all_targets = []
        group_meta: list[tuple[str, tuple[str, ...], frozenset[str]]] = []
        for prompt_id, raw_candidates in groups:
            group_spec = _adjudication_spec({**job, "candidates": raw_candidates}, config)
            group_targets = pairwise_targets(group_spec)
            all_candidates.extend(raw_candidates)
            all_targets.extend(group_targets)
            group_meta.append(
                (
                    prompt_id,
                    tuple(c.id for c in group_spec.candidates),
                    frozenset(t.match_id for t in group_targets),
                )
            )
        combined_spec = _adjudication_spec({**job, "candidates": all_candidates}, config)
        prepared = prepare_adjudication(combined_spec, targets=tuple(all_targets))
        return (
            replace(prepared, request=job_request(job, fallback=512).apply(prepared.request)),
            tuple(group_meta),
        )
    prepared = prepare_adjudication(_adjudication_spec(job, config))
    return replace(prepared, request=job_request(job, fallback=512).apply(prepared.request)), ()


def _extract_ballot(
    prepared: PreparedAdjudication, part_id: str, output: str, models: tuple[str, ...]
) -> tuple[BallotRecord, ...]:
    ballot = prepared.decode(part_id, output, actual_model_names=models)
    target = ballot.target
    if not ballot.recused and len(models) != 1:
        raise ConfigurationError("a pinned judgment must report one actual response model")
    return (
        BallotRecord(
            ballot_id=target.id,
            part_id=part_id,
            judge_id=target.judge.id,
            match_id=target.match_id,
            candidate_a=target.candidate_a.id,
            candidate_b=target.candidate_b.id,
            presentation_order=target.order.value,
            origin_model=target.candidate_a.origin.model,
            status="recused" if ballot.recused else "recorded",
            label=None if ballot.verdict is None else ballot.verdict.value,
            recusal_reason=target.recusal_reason,
            payload=ballot_document(ballot),
        ),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _CompiledAdjudication(CompiledJob):
    prepared: PreparedAdjudication
    prompt_groups: tuple[tuple[str, tuple[str, ...], frozenset[str]], ...] = ()


class AdjudicationCompiler(IdentityJobProjections, InlineDocumentResolution):
    kind = "adjudication"
    identity = CompilerIdentity(name="lmpool.adjudication", contract_version=4)

    def validate_defaults(self, job: Mapping[str, Any]) -> None:
        if "probability" in job:
            _probability_contract(job)

    def descriptor(self) -> JobKindDescriptor:
        from lmpool_adjudication.runs.graph_inputs import GENERATION_RESULT_SCHEMA

        return JobKindDescriptor(
            kind=self.kind,
            title="Pairwise adjudication",
            description="Judge fixed candidate pairs in both orders with origin recusal.",
            request_fields=REQUEST_FIELDS,
            configuration_fields=("probability",),
            config_schema={
                "type": "object",
                "required": ["name", "kind", "pool", "job"],
                "properties": {
                    "kind": {"const": self.kind},
                    "pool": pool_selector_schema(),
                    "job": {
                        "type": "object",
                        "required": ["task", "judges"],
                        "anyOf": [
                            {"required": ["candidates"]},
                            {"required": ["generation_prompt"]},
                            {"required": ["generation_prompts"]},
                            {"required": ["prompt_groups"]},
                        ],
                        "properties": {
                            "request": job_request_schema(fallback=512),
                            "max_output_tokens": False,
                            "panel": {"oneOf": [{"type": "string"}, {"type": "object"}]},
                            "probability": dict(PROBABILITY_CONTRACT_SCHEMA),
                            "generation_prompt": {"type": "string", "minLength": 1},
                            "generation_prompts": {
                                "oneOf": [
                                    {"const": "*"},
                                    {
                                        "type": "array",
                                        "items": {"type": "string", "minLength": 1},
                                        "minItems": 1,
                                    },
                                ]
                            },
                        },
                        "additionalProperties": True,
                    },
                },
                "additionalProperties": True,
            },
            projections=("progress", "result", "ballots"),
            input_ports={"generation": GENERATION_RESULT_SCHEMA},
            output_ports={"result": JUDGING_RESULT_SCHEMA},
            capabilities=(
                "validated_output",
                "ballot_projection",
                "origin_recusal",
                "versioned_judge_panel",
                "probability_evidence",
                "graph_job",
            ),
        )

    def resolve_job(
        self, job: Mapping[str, Any], *, spec: DeclarativeJobSpec, resolver: JobSourceResolver
    ) -> Mapping[str, Any]:
        return _resolve_panel(job, resolver)

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob:
        config = spec.compile_pool_config
        if config is None:
            if spec.pool_path is None:
                raise ConfigurationError("adjudication requires a pool configuration")
            config = load_pool_config(spec.pool_path)
        job = _resolved_job(spec)
        prepared, prompt_groups = _prepare(job, config)

        def extract(part_id: str, output: str, models: tuple[str, ...]) -> tuple[BallotRecord, ...]:
            return _extract_ballot(prepared, part_id, output, models)

        return _CompiledAdjudication(
            prepared=prepared,
            prompt_groups=prompt_groups,
            request=prepared.request,
            validator=prepared.validator,
            validator_id="lmpool.adjudication.verdict:2",
            ballot_extractor=extract,
            ballot_extractor_id="lmpool.adjudication.ballot:3",
            local_outputs=prepared.local_outputs,
            semantic_identity={
                "expected_slots": [expected_slot_document(target) for target in prepared.targets],
                "job": dict(job),
                **_pool_kind_identity(config),
                **_panel_provenance(prepared.spec.panel),
                **_probability_provenance(prepared.spec.probability),
                "judges": [
                    {
                        "id": judge.id,
                        "provider": judge.identity.provider,
                        "model": judge.identity.model,
                    }
                    for judge in prepared.spec.judges
                ],
            },
        )

    def compile_graph_node(
        self, spec: DeclarativeJobSpec, inputs: Mapping[str, CompiledJob]
    ) -> CompiledJob:
        from lmpool_adjudication.runs.graph_inputs import compile_judging_graph_node

        return compile_judging_graph_node(self, spec, inputs)

    def project_compiled_result(self, compiled: CompiledJob, result: object) -> object:
        if not isinstance(result, RunResult):
            raise ConfigurationError("adjudication projection requires a RunResult")
        if not isinstance(compiled, _CompiledAdjudication):
            raise ConfigurationError("adjudication projection is missing its prepared manifest")
        prepared = compiled.prepared
        stored = {row.ballot_id: row for row in result.ballots}
        decoded = []
        for part_id, output in result.items.items():
            row = stored.get(part_id)
            if row is None:
                raise ConfigurationError(f"accepted ballot {part_id!r} is missing durable evidence")
            _validate_panel_evidence(prepared.spec.panel, row.payload)
            _validate_probability_evidence(
                prepared.spec.probability, row.payload, recused=row.status == "recused"
            )
            decoded.append(
                prepared.decode(
                    part_id,
                    output,
                    actual_model_names=tuple(row.payload.get("actual_response_models", ())),
                )
            )
        summary = aggregate_adjudication(prepared.targets, tuple(decoded))
        pair_docs = [
            {
                "match_id": pair.match_id,
                "candidate_a": pair.candidate_a,
                "candidate_b": pair.candidate_b,
                "expected_ballots": pair.expected_ballots,
                "eligible_ballots": pair.eligible_ballots,
                "answered_ballots": pair.answered_ballots,
                "abstained_ballots": pair.abstained_ballots,
                "recused_ballots": pair.recused_ballots,
                "missing_ballot_ids": list(pair.missing_ballot_ids),
                "score_a": None if pair.score_a is None else str(pair.score_a),
                "winner": pair.winner,
                "order_disagreements": list(pair.order_disagreements),
                **(
                    {
                        "excluded_ballot_ids": [
                            value.part_id
                            for value in result.exclusions
                            if value.part_id in pair.missing_ballot_ids
                        ],
                        "unresolved_ballot_ids": [
                            part_id
                            for part_id in pair.missing_ballot_ids
                            if part_id not in {value.part_id for value in result.exclusions}
                        ],
                    }
                    if result.acceptance is not None
                    else {}
                ),
            }
            for pair in summary.pairs
        ]
        prompt_summaries = (
            {
                "prompts": [
                    {
                        "prompt_id": prompt_id,
                        "candidate_ids": list(cand_ids),
                        "pairs": [p for p in pair_docs if p["match_id"] in match_ids],
                    }
                    for prompt_id, cand_ids, match_ids in compiled.prompt_groups
                ]
            }
            if compiled.prompt_groups
            else {}
        )
        return {
            "run_id": result.run_id,
            "status": result.status.value,
            **_panel_provenance(prepared.spec.panel),
            **_probability_provenance(prepared.spec.probability),
            "expected_slots": [
                expected_slot_document(
                    target,
                    status=(
                        "recorded"
                        if target.id in result.items
                        else "excluded"
                        if any(item.part_id == target.id for item in result.exclusions)
                        else "failed"
                        if any(item.part_id == target.id for item in result.failures)
                        else "missing"
                    ),
                )
                for target in prepared.targets
            ],
            "exclusions": [item.document() for item in result.exclusions],
            "ballots": [
                {
                    **ballot_document(ballot),
                    "source_run_id": result.run_id,
                    "generation": stored[ballot.target.id].generation,
                }
                for ballot in summary.ballots
            ],
            "pairs": pair_docs,
            **prompt_summaries,
            "failures": result.failures,
            **(
                {
                    "acceptance": result.acceptance.document(),
                    "exclusions": [value.document() for value in result.exclusions],
                }
                if result.acceptance is not None
                else {}
            ),
        }

    def validate_pool_revision(self, compiled: CompiledJob, config: PoolConfig) -> None:
        if not isinstance(compiled, _CompiledAdjudication):
            raise ConfigurationError("adjudication requires its original judge identities")
        _validate_revision_kind(compiled, config)
        models = {model.name: ModelIdentity(model.provider, model.model) for model in config.models}
        for judge in compiled.prepared.spec.judges:
            if models.get(judge.pool_model) != judge.identity:
                raise ConfigurationError(
                    "rerun cannot change adjudication judge identities; submit a new job"
                )


def _pool_kind_identity(config: PoolConfig) -> dict[str, str]:
    return {"pool_kind": config.kind.value} if config.kind is PoolKind.BATCH else {}


def _validate_revision_kind(compiled: CompiledJob, config: PoolConfig) -> None:
    original = (compiled.semantic_identity or {}).get("pool_kind", PoolKind.ONLINE.value)
    if config.kind.value != original:
        raise ConfigurationError("rerun cannot change execution pool kind; submit a new job")
