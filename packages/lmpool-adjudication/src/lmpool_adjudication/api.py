
from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

from lmpool.errors import ConfigurationError

if TYPE_CHECKING:
    from lmpool.pool import OnlinePool

from .aggregation import AdjudicationResult, aggregate_adjudication
from .models import AdjudicationSpec, ModelIdentity
from .preparation import PreparedAdjudication, prepare_adjudication
from .tournament import (
    TournamentResult,
    TournamentRoundResult,
    TournamentSpec,
    aggregate_tournament,
    plan_tournament_round,
    prepare_tournament_round,
)


async def adjudicate(pool: OnlinePool, spec: AdjudicationSpec) -> AdjudicationResult:
    identities = {model.name: ModelIdentity(model.provider, model.model) for model in pool.models}
    for judge in spec.judges:
        if identities.get(judge.pool_model) != judge.identity:
            raise ConfigurationError(f"judge {judge.id!r} does not match the pool model identity")
    prepared = await asyncio.to_thread(prepare_adjudication, spec)
    return await _execute_prepared(pool, prepared)


async def _execute_prepared(pool: OnlinePool, prepared: PreparedAdjudication) -> AdjudicationResult:
    parts = tuple(part for part in prepared.request.parts if part.id not in prepared.local_outputs)
    ballots = list(prepared.decode_outputs(prepared.local_outputs))
    if parts:
        response = await pool.complete(
            replace(prepared.request, parts=parts), validate_result=prepared.validator
        )
        for part in parts:
            item = response.items.get(part.id)
            if item is None or len(item.model_names) != 1:
                raise ConfigurationError("a pinned judgment must report one actual response model")
            ballots.append(
                prepared.decode(part.id, item.content, actual_model_names=item.model_names)
            )
    return aggregate_adjudication(prepared.targets, tuple(ballots))


async def adjudicate_tournament(pool: OnlinePool, spec: TournamentSpec) -> TournamentResult:
    identities = {model.name: ModelIdentity(model.provider, model.model) for model in pool.models}
    for judge in spec.adjudication.judges:
        if identities.get(judge.pool_model) != judge.identity:
            raise ConfigurationError(f"judge {judge.id!r} does not match the pool model identity")
    history: tuple[TournamentRoundResult, ...] = ()
    for _number in range(spec.round_count):
        round = await asyncio.to_thread(plan_tournament_round, spec, history)
        prepared = await asyncio.to_thread(prepare_tournament_round, spec, round)
        summary = await _execute_prepared(pool, prepared)
        history = (*history, TournamentRoundResult(round, summary))
    return await asyncio.to_thread(aggregate_tournament, spec, history)
