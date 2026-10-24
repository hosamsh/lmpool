
from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from lmpool.logging import get_logger
from lmpool.tracing import JobTrace, JobTraceRecorder

logger = get_logger("trace")

DEFAULT_MAX_CONSECUTIVE_FAILURES = 3


class SafeJobTrace:
    def __init__(
        self,
        trace: JobTrace,
        *,
        max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
    ) -> None:
        self._trace = trace
        self._max_consecutive_failures = max_consecutive_failures
        self._consecutive_failures = 0
        self._disabled = False
        self._degraded = False

    @property
    def job_id(self) -> str:
        return self._trace.job_id

    @property
    def path(self) -> Path:
        return self._trace.path

    def response_metadata(self) -> Mapping[str, Any]:
        try:
            metadata = dict(self._trace.response_metadata())
        except Exception as exc:
            self._record_failure("response_metadata", exc)
            metadata = {}
        job_trace = dict(metadata.get("job_trace", {}))
        job_trace["degraded"] = self._degraded
        metadata["job_trace"] = job_trace
        return metadata

    async def record_schedule_decision(
        self,
        decision: object,
        *,
        completed_unit_ids: Sequence[str],
    ) -> None:
        await self._guard(
            "record_schedule_decision",
            lambda: self._trace.record_schedule_decision(
                decision, completed_unit_ids=completed_unit_ids
            ),
        )

    async def record_capacity_wait(
        self,
        *,
        wait_seconds: float,
        completed_unit_ids: Sequence[str],
    ) -> None:
        await self._guard(
            "record_capacity_wait",
            lambda: self._trace.record_capacity_wait(
                wait_seconds=wait_seconds, completed_unit_ids=completed_unit_ids
            ),
        )

    async def record_call_started(
        self,
        *,
        assignment: object,
        attempt: int,
        provider_payload: Mapping[str, Any] | None,
    ) -> None:
        await self._guard(
            "record_call_started",
            lambda: self._trace.record_call_started(
                assignment=assignment, attempt=attempt, provider_payload=provider_payload
            ),
        )

    async def record_call_succeeded(
        self,
        *,
        assignment: object,
        attempt: int,
        provider_payload: Mapping[str, Any] | None,
        result: object,
        duration_seconds: float,
        cost: Decimal,
    ) -> None:
        await self._guard(
            "record_call_succeeded",
            lambda: self._trace.record_call_succeeded(
                assignment=assignment,
                attempt=attempt,
                provider_payload=provider_payload,
                result=result,
                duration_seconds=duration_seconds,
                cost=cost,
            ),
        )

    async def record_call_failed(
        self,
        *,
        assignment: object,
        attempt: int,
        provider_payload: Mapping[str, Any] | None,
        error: BaseException,
        duration_seconds: float,
    ) -> None:
        await self._guard(
            "record_call_failed",
            lambda: self._trace.record_call_failed(
                assignment=assignment,
                attempt=attempt,
                provider_payload=provider_payload,
                error=error,
                duration_seconds=duration_seconds,
            ),
        )

    async def record_health_event(self, payload: Mapping[str, Any]) -> None:
        await self._guard(
            "record_health_event",
            lambda: self._trace.record_health_event(payload),
        )

    async def finish_success(self, response: object) -> None:
        await self._guard("finish_success", lambda: self._trace.finish_success(response))

    async def finish_error(self, error: BaseException) -> None:
        await self._guard("finish_error", lambda: self._trace.finish_error(error))

    async def _guard(self, operation: str, call: Callable[[], Awaitable[None]]) -> None:
        if self._disabled:
            return
        try:
            await call()
        except Exception as exc:
            self._record_failure(operation, exc)
        else:
            self._consecutive_failures = 0

    def _record_failure(self, operation: str, exc: Exception) -> None:
        first_failure = not self._degraded
        self._degraded = True
        self._consecutive_failures += 1
        if first_failure:
            logger.error(
                "lmpool.trace.write_failed",
                extra={
                    "job_id": _safe_job_id(self._trace),
                    "operation": operation,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
        if self._consecutive_failures >= self._max_consecutive_failures and not self._disabled:
            self._disabled = True
            logger.error(
                "lmpool.trace.disabled",
                extra={
                    "job_id": _safe_job_id(self._trace),
                    "consecutive_failures": self._consecutive_failures,
                },
            )


class SafeTraceRecorder:
    def __init__(
        self,
        recorder: JobTraceRecorder,
        *,
        max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
    ) -> None:
        self._recorder = recorder
        self._max_consecutive_failures = max_consecutive_failures

    async def start_job(
        self,
        *,
        request: object,
        plan: object,
        models: Sequence[object],
        policy: object | None,
    ) -> SafeJobTrace | None:
        try:
            trace = await self._recorder.start_job(
                request=request, plan=plan, models=models, policy=policy
            )
        except Exception as exc:
            logger.error(
                "lmpool.trace.start_failed",
                extra={"error_type": type(exc).__name__, "error": str(exc)},
            )
            return None
        return SafeJobTrace(trace, max_consecutive_failures=self._max_consecutive_failures)


def _safe_job_id(trace: JobTrace) -> str | None:
    try:
        return trace.job_id
    except Exception as exc:
        logger.warning(
            "lmpool.trace.job_id_unavailable",
            extra={"error_type": type(exc).__name__, "error": str(exc)},
        )
        return None


__all__ = ["DEFAULT_MAX_CONSECUTIVE_FAILURES", "SafeJobTrace", "SafeTraceRecorder"]
