from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, cast, runtime_checkable

from lmpool.response import Usage


@dataclass(frozen=True, slots=True)
class JobTraceConfig:
    root: str | Path = "lmp-jobs"
    capture_content: bool = False


@runtime_checkable
class JobTrace(Protocol):
    @property
    def job_id(self) -> str: ...

    @property
    def path(self) -> Path: ...

    def response_metadata(self) -> Mapping[str, Any]: ...

    async def record_schedule_decision(
        self,
        decision: object,
        *,
        completed_unit_ids: Sequence[str],
    ) -> None: ...

    async def record_capacity_wait(
        self,
        *,
        wait_seconds: float,
        completed_unit_ids: Sequence[str],
    ) -> None: ...

    async def record_call_started(
        self,
        *,
        assignment: object,
        attempt: int,
        provider_payload: Mapping[str, Any] | None,
    ) -> None: ...

    async def record_call_succeeded(
        self,
        *,
        assignment: object,
        attempt: int,
        provider_payload: Mapping[str, Any] | None,
        result: object,
        duration_seconds: float,
        cost: Decimal,
    ) -> None: ...

    async def record_call_failed(
        self,
        *,
        assignment: object,
        attempt: int,
        provider_payload: Mapping[str, Any] | None,
        error: BaseException,
        duration_seconds: float,
    ) -> None: ...

    async def record_health_event(self, payload: Mapping[str, Any]) -> None: ...

    async def finish_success(self, response: object) -> None: ...

    async def finish_error(self, error: BaseException) -> None: ...


@runtime_checkable
class JobTraceRecorder(Protocol):
    async def start_job(
        self,
        *,
        request: object,
        plan: object,
        models: Sequence[object],
        policy: object | None,
    ) -> JobTrace: ...


@dataclass(frozen=True, slots=True)
class FileJobTraceRecorder:
    config: JobTraceConfig = field(default_factory=JobTraceConfig)

    async def start_job(
        self,
        *,
        request: object,
        plan: object,
        models: Sequence[object],
        policy: object | None,
    ) -> JobTrace:
        started_at = datetime.now(UTC)
        timestamp = _timestamp(started_at)
        job_id = f"{timestamp}_{uuid.uuid4().hex[:8]}"
        root = Path(self.config.root)
        job_path = root / started_at.strftime("%Y-%m-%d") / job_id
        trace = FileJobTrace(
            config=self.config,
            job_id=job_id,
            path=job_path,
            started_at=started_at,
        )
        await trace.start(request=request, plan=plan, models=models, policy=policy)
        return trace


@dataclass
class FileJobTrace:
    config: JobTraceConfig
    job_id: str
    path: Path
    started_at: datetime

    def __post_init__(self) -> None:
        self._lock = asyncio.Lock()
        self._events_count = 0
        self._call_records: list[dict[str, Any]] = []
        self._metadata: dict[str, Any] = {}
        self._finished = False

    async def start(
        self,
        *,
        request: object,
        plan: object,
        models: Sequence[object],
        policy: object | None,
    ) -> None:
        await asyncio.to_thread((self.path / "models").mkdir, parents=True, exist_ok=True)
        self._metadata = {
            "version": 1,
            "job_id": self.job_id,
            "status": "running",
            "started_at": _isoformat(self.started_at),
            "finished_at": None,
            "duration_seconds": None,
            "trace_path": self.path.as_posix(),
            "capture_content": self.config.capture_content,
            "request": _request_summary(request),
            "policy": _to_jsonable(policy, capture_content=False),
            "models": [_to_jsonable(model, capture_content=False) for model in models],
            "artifacts": {
                "metadata": "metadata.json",
                "plan": "plan.json",
                "events": "events.jsonl",
                "final_output": "final_output.json",
                "model_calls": "models/",
            },
            "totals": _empty_totals(),
            "per_model": {},
            "calls": [],
            "error": None,
        }
        await self._write_json(self.path / "metadata.json", self._metadata)
        await self._write_json(
            self.path / "plan.json",
            _to_jsonable(plan, capture_content=self.config.capture_content),
        )
        await self.record_event("job.started", {"job_id": self.job_id})
        await self.record_event(
            "plan.created",
            {
                "work_units": len(tuple(_iterable_from(_field(plan, "work_units") or ()))),
                "reduce_units": len(tuple(_iterable_from(_field(plan, "reduce_units") or ()))),
                "estimated_cost_min": _decimal_string(_field(plan, "estimated_cost_min", "0")),
                "estimated_cost_max": _decimal_string(_field(plan, "estimated_cost_max", "0")),
            },
        )

    def response_metadata(self) -> Mapping[str, Any]:
        return {
            "job_trace": {
                "job_id": self.job_id,
                "path": self.path.as_posix(),
                "metadata": (self.path / "metadata.json").as_posix(),
                "final_output": (self.path / "final_output.json").as_posix(),
            }
        }

    async def record_schedule_decision(
        self,
        decision: object,
        *,
        completed_unit_ids: Sequence[str],
    ) -> None:
        assignments = tuple(_iterable_from(_field(decision, "assignments") or ()))
        await self.record_event(
            "schedule.decision",
            {
                "completed_unit_ids": tuple(completed_unit_ids),
                "wait_seconds": _field(decision, "wait_seconds"),
                "waiting_unit_ids": tuple(
                    str(unit_id)
                    for unit_id in _iterable_from(_field(decision, "waiting_unit_ids") or ())
                ),
                "assignments": [
                    _assignment_summary(assignment).to_dict() for assignment in assignments
                ],
            },
        )

    async def record_capacity_wait(
        self,
        *,
        wait_seconds: float,
        completed_unit_ids: Sequence[str],
    ) -> None:
        await self.record_event(
            "capacity.waited",
            {
                "wait_seconds": wait_seconds,
                "completed_unit_ids": tuple(completed_unit_ids),
            },
        )

    async def record_call_started(
        self,
        *,
        assignment: object,
        attempt: int,
        provider_payload: Mapping[str, Any] | None,
    ) -> None:
        await self.record_event(
            "call.started",
            {
                "attempt": attempt,
                "assignment": _assignment_summary(assignment).to_dict(),
                "provider_payload": _payload_summary(provider_payload),
            },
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
        await self._record_call(
            event_name="call.succeeded",
            summary=_call_summary(
                assignment=assignment,
                attempt=attempt,
                result=result,
                duration_seconds=duration_seconds,
                cost=cost,
                status="succeeded",
            ),
            payload=_call_payload(
                assignment=assignment,
                attempt=attempt,
                provider_payload=provider_payload,
                result=result,
                duration_seconds=duration_seconds,
                cost=cost,
                capture_content=self.config.capture_content,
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
        await self._record_call(
            event_name="call.failed",
            summary=_failed_call_summary(
                assignment=assignment,
                attempt=attempt,
                error=error,
                duration_seconds=duration_seconds,
                capture_content=self.config.capture_content,
            ),
            payload=_failed_call_payload(
                assignment=assignment,
                attempt=attempt,
                provider_payload=provider_payload,
                error=error,
                duration_seconds=duration_seconds,
                capture_content=self.config.capture_content,
            ),
        )

    async def record_health_event(self, payload: Mapping[str, Any]) -> None:
        await self.record_event("health.decision", dict(payload))

    async def finish_success(self, response: object) -> None:
        if self._finished:
            return
        await self._write_json(
            self.path / "final_output.json",
            _response_output(
                response,
                job_id=self.job_id,
                call_records=self._call_records,
                capture_content=self.config.capture_content,
            ),
        )
        await self.record_event(
            "job.finished",
            {
                "status": "succeeded",
                "usage": _usage_summary(_field(response, "usage")),
                "cost": _decimal_string(_field(response, "cost", "0")),
            },
        )
        await self._finish(status="succeeded", response=response, error=None)

    async def finish_error(self, error: BaseException) -> None:
        if self._finished:
            return
        await self._write_json(
            self.path / "final_output.json",
            _failed_response_output(
                job_id=self.job_id,
                error=error,
                call_records=self._call_records,
                capture_content=self.config.capture_content,
            ),
        )
        await self.record_event(
            "job.failed",
            {
                "status": "failed",
                "error": _error_summary(error, capture_content=self.config.capture_content),
            },
        )
        await self._finish(status="failed", response=None, error=error)

    async def record_event(self, event_type: str, payload: Mapping[str, Any]) -> None:
        event = {
            "time": _isoformat(datetime.now(UTC)),
            "event": event_type,
            "payload": _to_jsonable(payload, capture_content=self.config.capture_content),
        }
        async with self._lock:
            self._events_count += 1
            await asyncio.to_thread(_append_json_line, self.path / "events.jsonl", event)

    async def _finish(
        self,
        *,
        status: str,
        response: object | None,
        error: BaseException | None,
    ) -> None:
        finished_at = datetime.now(UTC)
        duration_seconds = (finished_at - self.started_at).total_seconds()
        async with self._lock:
            self._finished = True
            self._metadata.update(
                {
                    "status": status,
                    "finished_at": _isoformat(finished_at),
                    "duration_seconds": duration_seconds,
                    "totals": _totals(response=response, call_records=self._call_records),
                    "per_model": _per_model(self._call_records),
                    "calls": list(self._call_records),
                    "events_count": self._events_count,
                    "error": _error_summary(error, capture_content=self.config.capture_content),
                }
            )
            await self._write_json(self.path / "metadata.json", self._metadata)

    def _call_path(self, summary: Mapping[str, Any]) -> Path:
        model_name = str(summary.get("pool_model_name") or "unknown")
        unit_id = str(summary.get("unit_id") or "unit")
        attempt = int(summary.get("attempt") or 1)
        timestamp = _timestamp(datetime.now(UTC))
        model_dir = self.path / "models" / _safe_segment(model_name)
        filename = f"{timestamp}_{_safe_segment(unit_id)}_attempt-{attempt}.json"
        return model_dir / filename

    async def _record_call(
        self,
        *,
        event_name: str,
        summary: dict[str, Any],
        payload: Mapping[str, Any],
    ) -> None:
        call_path = self._call_path(summary)
        await self._write_json(call_path, payload)
        artifact = _relative_path(call_path, self.path)
        async with self._lock:
            self._call_records.append({**summary, "artifact": artifact})
        await self.record_event(event_name, {**summary, "artifact": artifact})

    @staticmethod
    async def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
        await asyncio.to_thread(_write_json_file, path, payload)


def _call_payload(
    *,
    assignment: object,
    attempt: int,
    provider_payload: Mapping[str, Any] | None,
    result: object,
    duration_seconds: float,
    cost: Decimal,
    capture_content: bool,
) -> dict[str, Any]:
    work_unit = _field(assignment, "work_unit")
    return {
        "status": "succeeded",
        "attempt": attempt,
        "assignment": _assignment_summary(assignment).to_dict(),
        "timing": {
            "duration_seconds": duration_seconds,
            "backend_latency_seconds": _field(result, "latency"),
        },
        "input": {
            "work_unit": _to_jsonable(work_unit, capture_content=capture_content),
            "provider_payload": _to_jsonable(provider_payload, capture_content=capture_content),
        },
        "output": _result_output(result, capture_content=capture_content),
        "usage": _usage_summary(_field(result, "usage")),
        "cost": _decimal_string(cost),
        "raw_provider_metadata": _raw_metadata(result, capture_content=capture_content),
    }


def _failed_call_payload(
    *,
    assignment: object,
    attempt: int,
    provider_payload: Mapping[str, Any] | None,
    error: BaseException,
    duration_seconds: float,
    capture_content: bool,
) -> dict[str, Any]:
    work_unit = _field(assignment, "work_unit")
    return {
        "status": "failed",
        "attempt": attempt,
        "assignment": _assignment_summary(assignment).to_dict(),
        "timing": {"duration_seconds": duration_seconds},
        "input": {
            "work_unit": _to_jsonable(work_unit, capture_content=capture_content),
            "provider_payload": _to_jsonable(provider_payload, capture_content=capture_content),
        },
        "error": _error_summary(error, capture_content=capture_content),
    }


def _call_summary(
    *,
    assignment: object,
    attempt: int,
    result: object,
    duration_seconds: float,
    cost: Decimal,
    status: str,
) -> dict[str, Any]:
    assignment_summary = _assignment_summary(assignment)
    usage = _usage_summary(_field(result, "usage"))
    return {
        "status": status,
        "attempt": attempt,
        "unit_id": assignment_summary.unit_id,
        "unit_kind": assignment_summary.unit_kind,
        "part_id": assignment_summary.part_id,
        "chunk_index": assignment_summary.chunk_index,
        "pool_model_name": assignment_summary.pool_model_name,
        "provider_model_name": str(_field(result, "model_name", "")),
        "duration_seconds": duration_seconds,
        "backend_latency_seconds": _field(result, "latency"),
        "usage": usage,
        "cost": _decimal_string(cost),
    }


def _failed_call_summary(
    *,
    assignment: object,
    attempt: int,
    error: BaseException,
    duration_seconds: float,
    capture_content: bool,
) -> dict[str, Any]:
    assignment_summary = _assignment_summary(assignment)
    return {
        "status": "failed",
        "attempt": attempt,
        "unit_id": assignment_summary.unit_id,
        "unit_kind": assignment_summary.unit_kind,
        "part_id": assignment_summary.part_id,
        "chunk_index": assignment_summary.chunk_index,
        "pool_model_name": assignment_summary.pool_model_name,
        "provider_model_name": None,
        "duration_seconds": duration_seconds,
        "backend_latency_seconds": None,
        "usage": _usage_summary(None),
        "cost": "0",
        "error": _error_summary(error, capture_content=capture_content),
    }


@dataclass(frozen=True, slots=True)
class _AssignmentSummary:
    unit_id: str | None
    unit_kind: Any
    part_id: Any
    chunk_index: Any
    pool_model_name: str | None
    backend: Any
    provider_model: Any
    estimated: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "unit_kind": self.unit_kind,
            "part_id": self.part_id,
            "chunk_index": self.chunk_index,
            "pool_model_name": self.pool_model_name,
            "backend": self.backend,
            "provider_model": self.provider_model,
            "estimated": self.estimated,
        }


def _assignment_summary(assignment: object) -> _AssignmentSummary:
    work_unit = _field(assignment, "work_unit", _field(assignment, "unit"))
    model_spec = _field(assignment, "model_spec", _field(assignment, "model"))
    original = _field(assignment, "original", assignment)
    model_assignment = _field(original, "assignment", original)
    unit_id = _first_present(
        _field(original, "unit_id"),
        _field(work_unit, "id"),
        _field(model_assignment, "unit_id"),
    )
    pool_model_name = _first_present(
        _field(model_spec, "name"),
        _field(model_assignment, "model_name"),
        _field(original, "model_name"),
    )
    return _AssignmentSummary(
        unit_id=None if unit_id is None else str(unit_id),
        unit_kind=_first_present(
            _field(work_unit, "kind"),
            _field(model_assignment, "unit_kind"),
        ),
        part_id=_field(work_unit, "part_id"),
        chunk_index=_field(work_unit, "chunk_index"),
        pool_model_name=None if pool_model_name is None else str(pool_model_name),
        backend=_field(model_spec, "backend"),
        provider_model=_field(model_spec, "model"),
        estimated={
            "input_tokens": _field(model_assignment, "estimated_input_tokens"),
            "output_tokens": _field(model_assignment, "estimated_output_tokens"),
            "cached_input_tokens": _field(model_assignment, "estimated_cached_input_tokens"),
            "cost_cold": _decimal_string(_field(model_assignment, "estimated_cost_cold", "0")),
            "cost_warm": _decimal_string(_field(model_assignment, "estimated_cost_warm", "0")),
            "reserved_tokens": _field(model_assignment, "total_reserved_tokens"),
        },
    )


def _request_summary(request: object) -> dict[str, Any]:
    messages = tuple(_iterable_from(_field(request, "messages") or ()))
    parts = tuple(_iterable_from(_field(request, "parts") or ()))
    return {
        "messages_count": len(messages),
        "parts_count": len(parts),
        "part_ids": tuple(str(_field(part, "id", "")) for part in parts),
        "part_content_lengths": {
            str(_field(part, "id", "")): len(str(_field(part, "content", ""))) for part in parts
        },
        "max_output_tokens": _field(request, "max_output_tokens"),
        "response_format": _type_name(_field(request, "response_format")),
        "preferences": _to_jsonable(_field(request, "preferences"), capture_content=False),
    }


def _response_output(
    response: object,
    *,
    job_id: str,
    call_records: Sequence[Mapping[str, Any]],
    capture_content: bool,
) -> dict[str, Any]:
    items_value = _field(response, "items", {})
    items = cast(Mapping[str, object], items_value) if isinstance(items_value, Mapping) else {}
    call_artifacts = _call_artifacts(call_records)
    return {
        "status": "succeeded",
        "job_id": job_id,
        "content": _content_value(_field(response, "content"), capture_content=capture_content),
        "items": {
            str(part_id): {
                "content": _content_value(_field(item, "content"), capture_content=capture_content),
                "usage": _usage_summary(_field(item, "usage")),
                "cost": _decimal_string(_field(item, "cost", "0")),
                "model_names": tuple(_iterable_from(_field(item, "model_names") or ())),
                "call_artifacts": _artifacts_for_part(call_artifacts, part_id),
            }
            for part_id, item in items.items()
        },
        "usage": _usage_summary(_field(response, "usage")),
        "cost": _decimal_string(_field(response, "cost", "0")),
        "model_names": tuple(_iterable_from(_field(response, "model_names") or ())),
        "call_artifacts": _artifacts_for_simple_response(call_artifacts),
    }


def _failed_response_output(
    *,
    job_id: str,
    error: BaseException,
    call_records: Sequence[Mapping[str, Any]],
    capture_content: bool,
) -> dict[str, Any]:
    return {
        "status": "failed",
        "job_id": job_id,
        "content": None,
        "items": {},
        "error": _error_summary(error, capture_content=capture_content),
        "call_artifacts": _artifacts_for_simple_response(_call_artifacts(call_records)),
    }


def _result_output(result: object, *, capture_content: bool) -> dict[str, Any]:
    return {
        "content": _content_value(_field(result, "content"), capture_content=capture_content),
        "model_name": _field(result, "model_name"),
    }


def _raw_metadata(result: object, *, capture_content: bool) -> Any:
    metadata = _field(result, "raw_metadata", {})
    if capture_content:
        return _to_jsonable(metadata, capture_content=True)
    mapping = cast(Mapping[object, object], metadata) if isinstance(metadata, Mapping) else {}
    return {"omitted": True, "key_count": len(mapping)}


def _payload_summary(provider_payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if provider_payload is None:
        return {"available": False}
    messages = provider_payload.get("messages")
    message_count = len(messages) if isinstance(messages, Sequence) else 0
    return {
        "available": True,
        "model": provider_payload.get("model"),
        "messages_count": message_count,
        "has_response_format": "response_format" in provider_payload,
    }


def _usage_summary(usage: object | None) -> dict[str, int]:
    if not isinstance(usage, Usage):
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_input_tokens": 0,
            "cache_write_input_tokens": 0,
        }
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cached_input_tokens": usage.cached_input_tokens,
        "cache_write_input_tokens": usage.cache_write_input_tokens,
    }


def _totals(
    *,
    response: object | None,
    call_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    usage = _usage_summary(_field(response, "usage") if response is not None else None)
    return {
        "backend_calls": len(call_records),
        "successful_calls": sum(
            1 for record in call_records if record.get("status") == "succeeded"
        ),
        "failed_calls": sum(1 for record in call_records if record.get("status") == "failed"),
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "cached_input_tokens": usage["cached_input_tokens"],
        "cache_write_input_tokens": usage["cache_write_input_tokens"],
        "cost": _decimal_string(_field(response, "cost", "0") if response is not None else "0"),
    }


def _empty_totals() -> dict[str, Any]:
    return {
        "backend_calls": 0,
        "successful_calls": 0,
        "failed_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 0,
        "cost": "0",
    }


def _per_model(call_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    totals: defaultdict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "backend_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_input_tokens": 0,
            "cache_write_input_tokens": 0,
            "cost": Decimal("0"),
            "duration_seconds": 0.0,
        }
    )
    for record in call_records:
        model_name = str(record.get("pool_model_name") or "unknown")
        model_total = totals[model_name]
        model_total["backend_calls"] += 1
        if record.get("status") == "succeeded":
            model_total["successful_calls"] += 1
        if record.get("status") == "failed":
            model_total["failed_calls"] += 1
        usage_value = record.get("usage")
        usage: Mapping[str, Any] = (
            cast(Mapping[str, Any], usage_value) if isinstance(usage_value, Mapping) else {}
        )
        model_total["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
        model_total["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
        model_total["cached_input_tokens"] += int(usage.get("cached_input_tokens", 0) or 0)
        model_total["cache_write_input_tokens"] += int(
            usage.get("cache_write_input_tokens", 0) or 0
        )
        model_total["cost"] += Decimal(str(record.get("cost", "0") or "0"))
        model_total["duration_seconds"] += float(record.get("duration_seconds", 0.0) or 0.0)
    return {
        model_name: {**values, "cost": _decimal_string(values["cost"])}
        for model_name, values in totals.items()
    }


def _call_artifacts(call_records: Sequence[Mapping[str, Any]]) -> dict[str | None, list[str]]:
    artifacts: defaultdict[str | None, list[str]] = defaultdict(list)
    for record in call_records:
        artifact = record.get("artifact")
        if not isinstance(artifact, str) or not artifact:
            continue
        part_id_value = record.get("part_id")
        part_id = None if part_id_value is None else str(part_id_value)
        artifacts[part_id].append(artifact)
    return dict(artifacts)


def _artifacts_for_part(
    artifacts: Mapping[str | None, Sequence[str]],
    part_id: object,
) -> list[str]:
    return list(artifacts.get(str(part_id), ()))


def _artifacts_for_simple_response(
    artifacts: Mapping[str | None, Sequence[str]],
) -> list[str]:
    if None in artifacts:
        return list(artifacts[None])
    combined: list[str] = []
    for paths in artifacts.values():
        combined.extend(paths)
    return combined


def _error_summary(error: BaseException | None, *, capture_content: bool) -> dict[str, Any] | None:
    if error is None:
        return None
    return {
        "type": type(error).__name__,
        "message": _content_value(str(error), capture_content=capture_content),
    }


def _to_jsonable(value: object, *, capture_content: bool) -> Any:
    jsonable = _walk_jsonable(value)
    return jsonable if capture_content else _redact_content(jsonable)


def _walk_jsonable(value: object) -> Any:
    if isinstance(value, str):
        return value
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, Decimal):
        return _decimal_string(value)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, type):
        return _type_name(value)
    if isinstance(value, Mapping | MappingProxyType):
        return {str(key): _walk_jsonable(item) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            dataclass_field.name: _walk_jsonable(getattr(value, dataclass_field.name))
            for dataclass_field in fields(value)
            if not dataclass_field.name.startswith("_")
            and dataclass_field.metadata.get("serialize", True)
        }
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        return [_walk_jsonable(item) for item in value]
    return repr(value)


def _redact_content(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: (
                _content_value(item, capture_content=False)
                if key in {"content", "text", "system", "message"} and isinstance(item, str)
                else _redact_content(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_content(item) for item in value]
    return value


def _content_value(value: object, *, capture_content: bool) -> object:
    if value is None:
        return None
    text = str(value)
    if capture_content:
        return text
    return {"omitted": True, "characters": len(text)}


def _field(
    value: object | None,
    name: str,
    default: object | None = None,
) -> object | None:
    if value is None:
        return default
    if isinstance(value, Mapping):
        mapping = cast(Mapping[str, object], value)
        return mapping.get(name, default)
    return getattr(value, name, default)


def _iterable_from(value: object) -> Sequence[object]:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return value
    return (value,)


def _first_present(*values: object | None) -> object | None:
    for value in values:
        if value is not None:
            return value
    return None


def _type_name(value: object | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return type(value).__name__


def _decimal_string(value: object) -> str:
    return str(value if isinstance(value, Decimal) else Decimal(str(value)))


def _timestamp(value: datetime) -> str:
    return value.strftime("%Y%m%dT%H%M%SZ")


def _isoformat(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _safe_segment(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip(".-_")
    if not normalized:
        normalized = "value"
    if len(normalized) <= 80:
        return normalized
    return f"{normalized[:64]}-{uuid.uuid5(uuid.NAMESPACE_URL, value).hex[:12]}"


def _relative_path(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _write_json_file(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_json_line(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
