
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, cast

from lmpool.config import PoolConfig, load_pool_config
from lmpool.errors import ConfigurationError
from lmpool.planning.estimator import build_estimator
from lmpool.request import CompletionRequest, Part
from lmpool.serialization import json_value
from lmpool.validation import mutable_json, require_positive_int
from lmpool_runs.ballots import BallotRecord
from lmpool_runs.compilers import CompiledJob, JobKindDescriptor, MaterializedPart
from lmpool_runs.declarative import DeclarativeJobSpec
from lmpool_runs.envelope import CompilerIdentity
from lmpool_runs.views import RunResult

from lmpool_adjudication import (
    PresentationOrder,
    TournamentRoundResult,
    TournamentSpec,
    aggregate_adjudication,
    aggregate_tournament,
    ballot_document,
    plan_tournament_round,
    prepare_adjudication,
    prepare_tournament_round,
    tournament_slot_id,
)

from .compiler import (
    AdjudicationCompiler,
    _adjudication_spec,
    _extract_ballot,
    _panel_provenance,
    _pool_kind_identity,
    _resolved_job,
    _validate_panel_evidence,
    _validate_revision_kind,
)
from .configuration import job_request


def _history(
    spec: TournamentSpec,
    outputs: Mapping[str, str | None],
    models: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[TournamentRoundResult, ...]:
    history: list[TournamentRoundResult] = []
    known: set[str] = set()
    for _number in range(spec.round_count):
        round = plan_tournament_round(spec, tuple(history))
        prepared = prepare_tournament_round(spec, round)
        known.update(target.id for target in prepared.targets)
        ballots = tuple(
            prepared.decode(
                target.id,
                output,
                actual_model_names=() if models is None else models.get(target.id, ()),
            )
            for target in prepared.targets
            if (output := outputs.get(target.id)) is not None
        )
        summary = aggregate_adjudication(prepared.targets, ballots)
        history.append(TournamentRoundResult(round, summary))
        if any(pair.missing_ballot_ids for pair in summary.pairs):
            break
    if any(output is not None and part_id not in known for part_id, output in outputs.items()):
        raise ConfigurationError("tournament output belongs to an unready or unknown round")
    return tuple(history)


@dataclass(frozen=True, slots=True, kw_only=True)
class _CompiledTournament(CompiledJob):
    tournament_spec: TournamentSpec

    def provider_request(self) -> CompletionRequest | None:
        request = super(_CompiledTournament, self).provider_request()
        if request is None:
            return None
        parts = tuple(part for part in request.parts if not part.metadata.get("local_only"))
        return replace(request, parts=parts) if parts else None


class TournamentCompiler(AdjudicationCompiler):
    kind = "tournament"
    identity = CompilerIdentity(name="lmpool.tournament", contract_version=2)

    def descriptor(self) -> JobKindDescriptor:
        original = super().descriptor()
        schema = cast(dict[str, Any], mutable_json(original.config_schema))
        schema["properties"]["job"]["properties"].update(
            {
                "rounds": {"type": ["integer", "null"], "minimum": 1, "default": None},
                "seed": {"type": "integer", "default": 0},
            }
        )
        return replace(
            original,
            config_schema=schema,
            configuration_fields=(*original.configuration_fields, "rounds", "seed"),
            title="Fixed-candidate tournament",
            description="Adaptive score-based rounds with explicit byes and origin recusal.",
            capabilities=(*original.capabilities, "adaptive_rounds"),
        )

    def validate_defaults(self, job: Mapping[str, Any]) -> None:
        super().validate_defaults(job)
        if job.get("rounds") is not None:
            require_positive_int(job["rounds"], "job.rounds", error_cls=ConfigurationError)
        if "seed" in job and type(job["seed"]) is not int:
            raise ConfigurationError("job.seed must be an integer")

    def compile(self, spec: DeclarativeJobSpec) -> CompiledJob:
        config = spec.compile_pool_config
        if config is None:
            if spec.pool_path is None:
                raise ConfigurationError("tournament requires a pool configuration")
            config = load_pool_config(spec.pool_path)
        job = _resolved_job(spec)
        tournament = TournamentSpec(
            _adjudication_spec(job, config),
            rounds=job.get("rounds"),
            seed=job.get("seed", 0),
        )
        initial = prepare_tournament_round(tournament, plan_tournament_round(tournament))
        parts = list(initial.request.parts)
        dependencies: dict[str, tuple[str, ...]] = {}
        inputs: dict[str, tuple[str, ...]] = {}
        prior = tuple(part.id for part in parts)
        preceding = prior
        possible = prepare_adjudication(tournament.adjudication)
        estimator = build_estimator(config)
        previews: dict[str, Part | None] = {}
        for judge in tournament.adjudication.judges:
            eligible = tuple(
                part
                for part in possible.request.parts
                if part.id not in possible.local_outputs
                and possible.target(part.id).judge.id == judge.id
            )
            previews[judge.id] = max(eligible, key=estimator.count_part, default=None)
        for number in range(1, tournament.round_count):
            current: list[str] = []
            for pair_number in range(len(tournament.adjudication.candidates) // 2):
                for judge in tournament.adjudication.judges:
                    preview = previews[judge.id]
                    for order in PresentationOrder:
                        part_id = tournament_slot_id(number, pair_number, judge.id, order.value)
                        current.append(part_id)
                        parts.append(
                            Part(
                                id=part_id,
                                content=(
                                    "Local origin recusal" if preview is None else preview.content
                                ),
                                splittable=False,
                                metadata={
                                    "requirements": {"allowed_model_names": [judge.pool_model]},
                                    "tournament_round": number,
                                    "local_only": preview is None,
                                },
                            )
                        )
                        dependencies[part_id] = preceding
                        inputs[part_id] = prior
            preceding = tuple(current)
            prior = (*prior, *current)

        def materialize(
            part: Part, outputs: Mapping[str, str | None], estimator: Any
        ) -> MaterializedPart:
            number = part.metadata["tournament_round"]
            history = _history(tournament, outputs)
            completed = history[:number]
            if len(completed) != number or any(
                pair.missing_ballot_ids
                for result in completed
                for pair in result.adjudication.pairs
            ):
                raise ConfigurationError("tournament round requires every preceding ballot")
            prepared = prepare_tournament_round(
                tournament, plan_tournament_round(tournament, completed)
            )
            resolved = next(value for value in prepared.request.parts if value.id == part.id)

            def extract(
                part_id: str, output: str, models: tuple[str, ...]
            ) -> tuple[BallotRecord, ...]:
                return _extract_ballot(prepared, part_id, output, models)

            return MaterializedPart(
                resolved, prepared.validator, extract, prepared.local_outputs.get(part.id)
            )

        def initial_extract(
            part_id: str, output: str, models: tuple[str, ...]
        ) -> tuple[BallotRecord, ...]:
            return _extract_ballot(initial, part_id, output, models)

        return _CompiledTournament(
            tournament_spec=tournament,
            request=job_request(job, fallback=512).apply(
                replace(initial.request, parts=tuple(parts))
            ),
            validator=initial.validator,
            validator_id="lmpool.tournament.verdict:1",
            ballot_extractor=initial_extract,
            ballot_extractor_id="lmpool.tournament.ballot:2",
            local_outputs=initial.local_outputs,
            dependencies=dependencies,
            dependency_inputs=inputs,
            dependency_materializer=materialize,
            dependency_materializer_id="lmpool.tournament.round:1",
            semantic_identity={
                "job": dict(job),
                **_pool_kind_identity(config),
                **_panel_provenance(tournament.adjudication.panel),
                "rounds": tournament.round_count,
                "seed": tournament.seed,
                "judges": [
                    {
                        "id": judge.id,
                        "provider": judge.identity.provider,
                        "model": judge.identity.model,
                    }
                    for judge in tournament.adjudication.judges
                ],
            },
        )

    def project_compiled_result(self, compiled: CompiledJob, result: object) -> object:
        if not isinstance(compiled, _CompiledTournament) or not isinstance(result, RunResult):
            raise ConfigurationError("tournament projection requires its manifest and RunResult")
        stored = {row.ballot_id: row for row in result.ballots}
        if any(part_id not in stored for part_id in result.items):
            raise ConfigurationError("accepted tournament ballot is missing durable evidence")
        for part_id in result.items:
            _validate_panel_evidence(
                compiled.tournament_spec.adjudication.panel, stored[part_id].payload
            )
        actual = {
            part_id: tuple(stored[part_id].payload.get("actual_response_models", ()))
            for part_id in result.items
        }
        summary = aggregate_tournament(
            compiled.tournament_spec, _history(compiled.tournament_spec, result.items, actual)
        )
        return {
            "run_id": result.run_id,
            "status": result.status.value,
            **_panel_provenance(compiled.tournament_spec.adjudication.panel),
            "complete": summary.complete,
            "planned_rounds": compiled.tournament_spec.round_count,
            "leaders": list(summary.leaders),
            "winner": summary.winner,
            "standings": [
                {
                    "candidate_id": standing.candidate_id,
                    "points": str(standing.points),
                    "matches": standing.matches,
                    "answered_ballots": standing.answered_ballots,
                    "unresolved_matches": standing.unresolved_matches,
                    "byes": standing.byes,
                }
                for standing in summary.standings
            ],
            "rounds": [
                {
                    "number": value.round.number,
                    "bye": value.round.bye,
                    "pairs": [
                        {
                            "candidate_a": pair.candidate_a,
                            "candidate_b": pair.candidate_b,
                            "rematch": value.round.pairs[index].rematch,
                            "score_a": None if pair.score_a is None else str(pair.score_a),
                            "winner": pair.winner,
                            "expected_ballots": pair.expected_ballots,
                            "eligible_ballots": pair.eligible_ballots,
                            "answered_ballots": pair.answered_ballots,
                            "abstained_ballots": pair.abstained_ballots,
                            "recused_ballots": pair.recused_ballots,
                            "missing_ballot_ids": list(pair.missing_ballot_ids),
                            "order_disagreements": list(pair.order_disagreements),
                        }
                        for index, pair in enumerate(value.adjudication.pairs)
                    ],
                    "ballots": [ballot_document(ballot) for ballot in value.adjudication.ballots],
                }
                for value in summary.rounds
            ],
            "failures": result.failures,
        }

    def project_compiled_part_result(
        self, compiled: CompiledJob, result: object, part_id: str
    ) -> object:
        if not isinstance(compiled, _CompiledTournament) or not isinstance(result, RunResult):
            raise ConfigurationError(
                "tournament part projection requires its manifest and RunResult"
            )
        if part_id not in result.items:
            raise ConfigurationError("tournament part projection requires an accepted output")
        selected = tuple(
            row for row in result.ballots if row.part_id == part_id and row.ballot_id == part_id
        )
        if len(selected) != 1:
            raise ConfigurationError(
                "accepted tournament part must have exactly one durable ballot"
            )
        _validate_panel_evidence(compiled.tournament_spec.adjudication.panel, selected[0].payload)
        return {
            "run_id": result.run_id,
            "status": result.status.value,
            **_panel_provenance(compiled.tournament_spec.adjudication.panel),
            "part_id": part_id,
            "ballots": [json_value(selected[0].payload)],
        }

    def validate_pool_revision(self, compiled: CompiledJob, config: PoolConfig) -> None:
        if not isinstance(compiled, _CompiledTournament):
            raise ConfigurationError("tournament revision requires its original manifest")
        _validate_revision_kind(compiled, config)
        replacement = _adjudication_spec(
            {
                "task": compiled.tournament_spec.adjudication.task,
                "candidates": [
                    {
                        "id": candidate.id,
                        "content": candidate.content,
                        "origin": {
                            "provider": candidate.origin.provider,
                            "model": candidate.origin.model,
                        },
                    }
                    for candidate in compiled.tournament_spec.adjudication.candidates
                ],
                "judges": [
                    {"id": judge.id, "model": judge.pool_model}
                    for judge in compiled.tournament_spec.adjudication.judges
                ],
            },
            config,
        )
        if tuple(judge.identity for judge in replacement.judges) != tuple(
            judge.identity for judge in compiled.tournament_spec.adjudication.judges
        ):
            raise ConfigurationError("rerun cannot change tournament judge identities")
