from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from lmpool.backends.base import BackendResult
from lmpool.execution.units import Assignment, cost_for
from lmpool.response import Usage

from lmpool_runs._shared import _failure_detail, _failure_stage, _offload
from lmpool_runs.views import WorkStatus

if TYPE_CHECKING:
    from lmpool_runs.repository import RunRepository


class _DurableExecutionObserver:
    def __init__(
        self,
        repository: RunRepository,
        run_id: str,
        *,
        generation: int,
        part_id: str | None = None,
        unit_id: str | None = None,
    ) -> None:
        self.repository = repository
        self.run_id = run_id
        self.generation = generation
        self.part_id = part_id
        self.unit_id = unit_id
        self._attempt_ids: dict[tuple[str, int, str], int] = {}

    @staticmethod
    def _key(assignment: Assignment, attempt: int) -> tuple[str, int, str]:
        return (assignment.work_unit.id, attempt, assignment.model_spec.name)

    async def attempt_started(self, assignment: Assignment, attempt: int) -> None:
        part_id = self.part_id or assignment.work_unit.part_id or "result"
        attempt_id = await _offload(
            self.repository.start_attempt,
            self.run_id,
            part_id,
            unit_id=self.unit_id or assignment.work_unit.id,
            model_name=assignment.model_spec.name,
            provider=assignment.model_spec.provider,
            requested_output_tokens=assignment.assignment.estimated_output_tokens,
            expected_generation=self.generation,
        )
        self._attempt_ids[self._key(assignment, attempt)] = attempt_id

    async def attempt_succeeded(
        self, assignment: Assignment, attempt: int, result: BackendResult
    ) -> None:
        attempt_id = self._attempt_ids.pop(self._key(assignment, attempt))
        actual_cost = cost_for(assignment.model_spec, result.usage)
        await _offload(self.repository.observe_forecast, assignment, result.usage, actual_cost)
        await _offload(
            self.repository.finish_attempt,
            attempt_id,
            status=WorkStatus.SUCCEEDED.value,
            model_name=assignment.model_spec.name,
            provider=assignment.model_spec.provider,
            cost=actual_cost,
            input_tokens=result.usage.input_tokens,
            cached_input_tokens=result.usage.cached_input_tokens,
            cache_write_input_tokens=result.usage.cache_write_input_tokens,
            output_tokens=result.usage.output_tokens,
            output=result.content,
            finish_reason=result.finish_reason,
            reasoning_tokens=result.reasoning_tokens,
        )

    async def attempt_failed(
        self,
        assignment: Assignment,
        attempt: int,
        error: BaseException,
        usage: Usage | None,
        *,
        finish_reason: str | None = None,
        reasoning_tokens: int | None = None,
    ) -> None:
        attempt_id = self._attempt_ids.pop(self._key(assignment, attempt))
        actual_cost = Decimal(0) if usage is None else cost_for(assignment.model_spec, usage)
        if usage is not None:
            await _offload(self.repository.observe_forecast, assignment, usage, actual_cost)
        status_code, provider_code, retry_after_seconds = _failure_detail(error)
        await _offload(
            self.repository.finish_attempt,
            attempt_id,
            status=WorkStatus.FAILED.value,
            model_name=assignment.model_spec.name,
            provider=assignment.model_spec.provider,
            cost=actual_cost,
            finish_reason=finish_reason,
            reasoning_tokens=reasoning_tokens,
            failure_code=type(error).__name__,
            message=str(error),
            retryable=True,
            stage=_failure_stage(error),
            status_code=status_code,
            provider_code=provider_code,
            retry_after_seconds=retry_after_seconds,
            input_tokens=0 if usage is None else usage.input_tokens,
            cached_input_tokens=0 if usage is None else usage.cached_input_tokens,
            cache_write_input_tokens=0 if usage is None else usage.cache_write_input_tokens,
            output_tokens=0 if usage is None else usage.output_tokens,
        )

    async def attempt_deferred(self, assignment: Assignment, attempt: int) -> None:
        attempt_id = self._attempt_ids.pop(self._key(assignment, attempt), None)
        if attempt_id is None:
            return
        await _offload(self.repository.discard_attempt, attempt_id)
