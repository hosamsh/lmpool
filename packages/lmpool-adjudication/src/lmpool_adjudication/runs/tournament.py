
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, cast

from lmpool.config import PoolConfig, load_pool_config
from lmpool.errors import ConfigurationError
from lmpool.planning.estimator import build_estimator
from lmpool.request import CompletionRequest, Part
from lmpool.serialization import canonical_hash, json_value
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
    expected_slot_document,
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
    _parse_prompt_groups,
    _pool_kind_identity,
    _probability_provenance,
    _resolved_job,
    _validate_panel_evidence,
    _validate_probability_evidence,
    _validate_revision_kind,
)
from .configuration import job_request


def _prompt_slot_prefix(prompt_id: str) -> str:
    return f"p{canonical_hash(prompt_id)[:12]}-"


def _history(
    spec: TournamentSpec,
    outputs: Mapping[str, str | None],
    models: Mapping[str, tuple[str, ...]] | None = None,
    *,
    slot_prefix: str = "",
) -> tuple[TournamentRoundResult, ...]:
    history: list[TournamentRoundResult] = []
    known: set[str] = set()
    for _number in range(spec.round_count):
        round = plan_tournament_round(spec, tuple(history), slot_prefix=slot_prefix)
        prepared = prepare_tournament_round(spec, round, slot_prefix=slot_prefix)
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
    prompt_tournaments: tuple[tuple[str, str, TournamentSpec], ...] = ()

    def provider_request(self) -> CompletionRequest | None:
        request = super(_CompiledTournament, self).provider_request()
        if request is None:
            return None
        parts = tuple(part for part in request.parts if not part.metadata.get("local_only"))
        return replace(request, parts=parts) if parts else None


def _project_single_tournament(
    tournament: TournamentSpec,
    result: RunResult,
    stored: Mapping[str, Any],
    items: Mapping[str, str],
    excluded_ids: set[str],
    failed_ids: set[str],
    *,
    slot_prefix: str = "",
) -> dict[str, Any]:
    actual = {
        part_id: tuple(stored[part_id].payload.get("actual_response_models", ()))
        for part_id in items
    }
    summary = aggregate_tournament(
        tournament,
        _history(tournament, items, actual, slot_prefix=slot_prefix),
        slot_prefix=slot_prefix,
    )
    seen_slot_keys: dict[tuple[frozenset[str], str, PresentationOrder], int] = {}
    expected_slots: list[dict[str, Any]] = []
    flat_ballots: list[dict[str, Any]] = []
    trial_by_ballot: dict[str, str] = {}
    for value in summary.rounds:
        prepared_round = prepare_tournament_round(
            tournament, value.round, slot_prefix=slot_prefix
        )
        for target in prepared_round.targets:
            pair_key = (
                frozenset((target.candidate_a.id, target.candidate_b.id)),
                target.judge.id,
                target.order,
            )
            occurrence = seen_slot_keys.get(pair_key, 0)
            seen_slot_keys[pair_key] = occurrence + 1
            slot_status = (
                "recorded"
                if target.id in items
                else "excluded"
                if target.id in excluded_ids
                else "failed"
                if target.id in failed_ids
                else "missing"
            )
            slot_doc = expected_slot_document(target, status=slot_status)
            if occurrence > 0:
                trial_id = f"round-{value.round.number}"
                slot_doc["trial_id"] = trial_id
                trial_by_ballot[target.id] = trial_id
            expected_slots.append(slot_doc)
        for ballot in value.adjudication.ballots:
            doc: dict[str, Any] = {
                **ballot_document(ballot),
                "source_run_id": result.run_id,
                "generation": stored[ballot.target.id].generation,
            }
            if ballot.target.id in trial_by_ballot:
                doc["trial_id"] = trial_by_ballot[ballot.target.id]
            flat_ballots.append(doc)
    return {
        "complete": summary.complete,
        "planned_rounds": tournament.round_count,
        "leaders": list(summary.leaders),
        "winner": summary.winner,
        "expected_slots": expected_slots,
        "ballots": flat_ballots,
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
    }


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

        if "prompt_groups" in job and job["prompt_groups"] is not None:
            groups = _parse_prompt_groups(job)
            prompt_tournaments = tuple(
                (
                    prompt_id,
                    _prompt_slot_prefix(prompt_id),
                    TournamentSpec(
                        _adjudication_spec({**job, "candidates": raw_candidates}, config),
                        rounds=job.get("rounds"),
                        seed=job.get("seed", 0),
                    ),
                )
                for prompt_id, raw_candidates in groups
            )
        else:
            single = TournamentSpec(
                _adjudication_spec(job, config),
                rounds=job.get("rounds"),
                seed=job.get("seed", 0),
            )
            prompt_tournaments = (("", "", single),)

        is_multi = len(prompt_tournaments) > 1 or bool(prompt_tournaments[0][0])
        estimator = build_estimator(config)
        parts: list[Part] = []
        dependencies: dict[str, tuple[str, ...]] = {}
        inputs: dict[str, tuple[str, ...]] = {}
        local_outputs: dict[str, str] = {}
        initial_by_part: dict[str, Any] = {}
        tournaments_by_prompt: dict[str, tuple[str, TournamentSpec]] = {}
        base_request: CompletionRequest | None = None

        for prompt_id, slot_prefix, tournament in prompt_tournaments:
            tournaments_by_prompt[prompt_id] = (slot_prefix, tournament)
            initial = prepare_tournament_round(
                tournament,
                plan_tournament_round(tournament, slot_prefix=slot_prefix),
                slot_prefix=slot_prefix,
            )
            if base_request is None:
                base_request = initial.request
            for part in initial.request.parts:
                parts.append(part)
                initial_by_part[part.id] = initial
            local_outputs.update(initial.local_outputs)
            prior = tuple(part.id for part in initial.request.parts)
            preceding = prior
            possible = prepare_adjudication(tournament.adjudication)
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
                            part_id = tournament_slot_id(
                                number, pair_number, judge.id, order.value, prefix=slot_prefix
                            )
                            current.append(part_id)
                            parts.append(
                                Part(
                                    id=part_id,
                                    content=(
                                        "Local origin recusal"
                                        if preview is None
                                        else preview.content
                                    ),
                                    splittable=False,
                                    metadata={
                                        "requirements": {
                                            "allowed_model_names": [judge.pool_model]
                                        },
                                        "tournament_round": number,
                                        "tournament_prompt_id": prompt_id,
                                        "local_only": preview is None,
                                    },
                                )
                            )
                            dependencies[part_id] = preceding
                            inputs[part_id] = prior
                preceding = tuple(current)
                prior = (*prior, *current)

        assert base_request is not None
        primary_tournament = prompt_tournaments[0][2]

        def materialize(
            part: Part, outputs: Mapping[str, str | None], estimator: Any
        ) -> MaterializedPart:
            number = part.metadata["tournament_round"]
            prompt_id = str(part.metadata.get("tournament_prompt_id", ""))
            slot_prefix, tournament = tournaments_by_prompt[prompt_id]
            scoped_outputs = (
                {k: v for k, v in outputs.items() if k.startswith(slot_prefix)}
                if slot_prefix
                else outputs
            )
            history = _history(tournament, scoped_outputs, slot_prefix=slot_prefix)
            completed = history[:number]
            if len(completed) != number or any(
                pair.missing_ballot_ids
                for result in completed
                for pair in result.adjudication.pairs
            ):
                raise ConfigurationError("tournament round requires every preceding ballot")
            prepared = prepare_tournament_round(
                tournament,
                plan_tournament_round(tournament, completed, slot_prefix=slot_prefix),
                slot_prefix=slot_prefix,
            )
            resolved = next(value for value in prepared.request.parts if value.id == part.id)

            def extract(
                part_id: str, output: str, models: tuple[str, ...]
            ) -> tuple[BallotRecord, ...]:
                return _extract_ballot(prepared, part_id, output, models)

            return MaterializedPart(
                resolved, prepared.validator, extract, prepared.local_outputs.get(part.id)
            )

        def initial_validator(part_id: str | None, output: str) -> str | None:
            prepared = initial_by_part.get(part_id or "")
            if prepared is None:
                raise ConfigurationError(f"unknown tournament ballot: {part_id!r}")
            return prepared.validator(part_id, output)

        def initial_extract(
            part_id: str, output: str, models: tuple[str, ...]
        ) -> tuple[BallotRecord, ...]:
            prepared = initial_by_part.get(part_id)
            if prepared is None:
                raise ConfigurationError(f"unknown tournament ballot: {part_id!r}")
            return _extract_ballot(prepared, part_id, output, models)

        return _CompiledTournament(
            tournament_spec=primary_tournament,
            prompt_tournaments=prompt_tournaments if is_multi else (),
            request=job_request(job, fallback=512).apply(replace(base_request, parts=tuple(parts))),
            validator=initial_validator,
            validator_id="lmpool.tournament.verdict:1",
            ballot_extractor=initial_extract,
            ballot_extractor_id="lmpool.tournament.ballot:2",
            local_outputs=local_outputs,
            dependencies=dependencies,
            dependency_inputs=inputs,
            dependency_materializer=materialize,
            dependency_materializer_id="lmpool.tournament.round:1",
            semantic_identity={
                "job": dict(job),
                **_pool_kind_identity(config),
                **_panel_provenance(primary_tournament.adjudication.panel),
                "rounds": primary_tournament.round_count,
                "seed": primary_tournament.seed,
                "judges": [
                    {
                        "id": judge.id,
                        "provider": judge.identity.provider,
                        "model": judge.identity.model,
                    }
                    for judge in primary_tournament.adjudication.judges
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
            row = stored[part_id]
            _validate_panel_evidence(
                compiled.tournament_spec.adjudication.panel, row.payload
            )
            _validate_probability_evidence(
                compiled.tournament_spec.adjudication.probability,
                row.payload,
                recused=row.status == "recused",
            )
        excluded_ids = {item.part_id for item in result.exclusions}
        failed_ids = {item.part_id for item in result.failures if item.part_id is not None}

        if not compiled.prompt_tournaments:
            projected = _project_single_tournament(
                compiled.tournament_spec,
                result,
                stored,
                result.items,
                excluded_ids,
                failed_ids,
            )
            return {
                "run_id": result.run_id,
                "status": result.status.value,
                **_panel_provenance(compiled.tournament_spec.adjudication.panel),
                **_probability_provenance(compiled.tournament_spec.adjudication.probability),
                "complete": projected["complete"],
                "planned_rounds": projected["planned_rounds"],
                "leaders": projected["leaders"],
                "winner": projected["winner"],
                "expected_slots": projected["expected_slots"],
                "exclusions": [item.document() for item in result.exclusions],
                "ballots": projected["ballots"],
                "standings": projected["standings"],
                "rounds": projected["rounds"],
                "failures": result.failures,
            }

        all_expected_slots: list[dict[str, Any]] = []
        all_ballots: list[dict[str, Any]] = []
        all_standings: list[dict[str, Any]] = []
        all_rounds: list[dict[str, Any]] = []
        prompt_docs: list[dict[str, Any]] = []
        all_complete = True
        max_rounds = 0

        for prompt_id, slot_prefix, tournament in compiled.prompt_tournaments:
            scoped_items = {
                k: v for k, v in result.items.items() if k.startswith(slot_prefix)
            }
            projected = _project_single_tournament(
                tournament,
                result,
                stored,
                scoped_items,
                excluded_ids,
                failed_ids,
                slot_prefix=slot_prefix,
            )
            all_complete = all_complete and bool(projected["complete"])
            max_rounds = max(max_rounds, int(projected["planned_rounds"]))
            all_expected_slots.extend(projected["expected_slots"])
            all_ballots.extend(projected["ballots"])
            for standing in projected["standings"]:
                all_standings.append({"prompt_id": prompt_id, **standing})
            for rnd in projected["rounds"]:
                all_rounds.append({"prompt_id": prompt_id, **rnd})
            prompt_docs.append(
                {
                    "prompt_id": prompt_id,
                    "complete": projected["complete"],
                    "planned_rounds": projected["planned_rounds"],
                    "leaders": projected["leaders"],
                    "winner": projected["winner"],
                    "standings": projected["standings"],
                    "rounds": projected["rounds"],
                }
            )

        winners = [p["winner"] for p in prompt_docs if p["winner"] is not None]
        return {
            "run_id": result.run_id,
            "status": result.status.value,
            **_panel_provenance(compiled.tournament_spec.adjudication.panel),
            **_probability_provenance(compiled.tournament_spec.adjudication.probability),
            "complete": all_complete,
            "planned_rounds": max_rounds,
            "leaders": winners,
            "winner": winners[0] if len(prompt_docs) == 1 and winners else None,
            "expected_slots": all_expected_slots,
            "exclusions": [item.document() for item in result.exclusions],
            "ballots": all_ballots,
            "standings": all_standings,
            "rounds": all_rounds,
            "prompts": prompt_docs,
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
