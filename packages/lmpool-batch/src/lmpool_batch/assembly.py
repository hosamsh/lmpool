
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from lmpool.backends.base import BackendResult
from lmpool.execution.assembler import ResponseAssembler
from lmpool.execution.reducer import build_reduce_request
from lmpool.execution.units import Assignment, Completed, WastedCall
from lmpool.planning.plan import ExecutionPlan, WorkUnit
from lmpool.request import CompletionRequest
from lmpool.response import CompletionResponse, Usage

from lmpool_batch.models import AcceptedBatchResult, BatchUnitState, batch_model_view


def assemble_response(
    *,
    model_of: Any,
    request: CompletionRequest,
    plan: ExecutionPlan,
    units: Mapping[str, BatchUnitState],
    job_id: str,
) -> CompletionResponse:
    plan_units = {unit.id: unit for unit in (*plan.work_units, *plan.reduce_units)}
    completed: list[Completed] = []
    wasted: list[WastedCall] = []
    for state in units.values():
        accepted = cast(AcceptedBatchResult, state.accepted)
        raw = plan_units[state.unit_id]
        model_name = next(item.model_name for item in state.attempts if item.status == "accepted")
        model = batch_model_view(model_of(model_name))
        executable = (
            raw
            if isinstance(raw, WorkUnit)
            else build_reduce_request(
                raw,
                [
                    (index, cast(AcceptedBatchResult, units[item].accepted).content)
                    for index, item in enumerate(raw.chunk_unit_ids)
                ],
            )
        )
        assignment = next(
            item for item in executable.candidate_assignments if item.model_name == model_name
        )
        completed.append(
            Completed(
                Assignment(executable, model, assignment),
                BackendResult(
                    accepted.content,
                    accepted.usage,
                    accepted.provider_model,
                    0.0,
                    accepted.raw_metadata,
                ),
            )
        )
        for attempt in state.attempts:
            if attempt.status == "rejected" or (
                attempt.status == "error" and attempt.usage != Usage()
            ):
                wasted.append(
                    WastedCall(
                        executable.part_id,
                        batch_model_view(model_of(attempt.model_name)),
                        attempt.usage,
                    )
                )
    return ResponseAssembler().build(
        request, plan, completed, wasted=wasted, metadata={"batch_job_id": job_id}
    )


__all__ = ["assemble_response"]
