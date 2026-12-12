from __future__ import annotations

from decimal import Decimal

from lmpool.telemetry import sanitize_finish_reason, sanitize_reasoning_tokens

from lmpool_runs._shared import _now
from lmpool_runs.errors import RunNotFoundError
from lmpool_runs.repository._session import _decimal_add
from lmpool_runs.repository.base import RepositoryBase
from lmpool_runs.views import (
    AttemptDetailView,
    AttemptView,
    WorkStatus,
    _attempt_detail_from_row,
)


class AttemptsAggregate(RepositoryBase):
    def start_attempt(
        self,
        run_id: str,
        part_id: str,
        *,
        unit_id: str | None = None,
        model_name: str | None = None,
        provider: str | None = None,
        requested_output_tokens: int | None = None,
        expected_generation: int | None = None,
    ) -> int:
        with self._connect() as db:
            generation = self._generation(db, run_id, expected_generation)
            revision = db.execute(
                "SELECT COALESCE(MAX(revision),0) FROM config_revisions WHERE run_id=?",
                (run_id,),
            ).fetchone()[0]
            cursor = db.execute(
                "INSERT INTO attempts(run_id,part_id,unit_id,generation,revision,status,model_name,provider,requested_output_tokens,started_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    part_id,
                    unit_id or part_id,
                    generation,
                    revision,
                    WorkStatus.RUNNING.value,
                    model_name,
                    provider,
                    requested_output_tokens,
                    _now(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an attempt id")
            return cursor.lastrowid

    def discard_attempt(self, attempt_id: int) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT status FROM attempts WHERE attempt_id=?", (attempt_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown attempt: {attempt_id}")
            if row["status"] != WorkStatus.RUNNING.value:
                raise RuntimeError(
                    f"Refusing to discard non-running attempt {attempt_id} "
                    f"(status={row['status']!r})"
                )
            db.execute("DELETE FROM attempts WHERE attempt_id=?", (attempt_id,))

    def running_attempt(
        self,
        run_id: str,
        part_id: str,
        *,
        expected_generation: int | None = None,
    ) -> int | None:
        with self._connect() as db:
            generation = self._generation(db, run_id, expected_generation)
            row = db.execute(
                "SELECT attempt_id FROM attempts WHERE run_id=? AND part_id=? "
                "AND generation=? AND status=? "
                "ORDER BY attempt_id DESC LIMIT 1",
                (run_id, part_id, generation, WorkStatus.RUNNING.value),
            ).fetchone()
        return None if row is None else int(row[0])

    def cancel_running_attempts(
        self,
        run_id: str,
        part_id: str,
        *,
        expected_generation: int | None = None,
    ) -> None:
        with self._connect() as db:
            generation = self._generation(db, run_id, expected_generation)
            db.execute(
                "UPDATE attempts SET status=?,reconciled=?,finished_at=? "
                "WHERE run_id=? AND part_id=? AND generation=? AND status=?",
                (
                    WorkStatus.CANCELLED.value,
                    "cancel_requested",
                    _now(),
                    run_id,
                    part_id,
                    generation,
                    WorkStatus.RUNNING.value,
                ),
            )

    def finish_attempt(
        self,
        attempt_id: int,
        *,
        status: str,
        model_name: str | None = None,
        provider: str | None = None,
        cost: Decimal = Decimal(0),
        failure_code: str | None = None,
        message: str | None = None,
        retryable: bool | None = None,
        input_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_write_input_tokens: int = 0,
        output_tokens: int = 0,
        requested_output_tokens: int | None = None,
        finish_reason: str | None = None,
        reasoning_tokens: int | None = None,
        output: str | None = None,
        stage: str | None = None,
        status_code: int | None = None,
        provider_code: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT run_id,part_id,unit_id,generation,cost FROM attempts WHERE attempt_id=?",
                (attempt_id,),
            ).fetchone()
            if previous is None:
                raise KeyError(f"Unknown attempt: {attempt_id}")
            db.execute(
                "UPDATE attempts SET status=?,model_name=COALESCE(?,model_name),provider=COALESCE(?,provider),cost=?,failure_code=?,failure_message=?,retryable=?,failure_stage=?,failure_status_code=?,failure_provider_code=?,failure_retry_after_seconds=?,input_tokens=?,cached_input_tokens=?,cache_write_input_tokens=?,output_tokens=?,requested_output_tokens=COALESCE(?,requested_output_tokens),finish_reason=?,reasoning_tokens=?,output_text=COALESCE(?,output_text),finished_at=? WHERE attempt_id=?",
                (
                    status,
                    model_name,
                    provider,
                    str(cost),
                    failure_code,
                    message,
                    retryable,
                    stage,
                    status_code,
                    provider_code,
                    retry_after_seconds,
                    input_tokens,
                    cached_input_tokens,
                    cache_write_input_tokens,
                    output_tokens,
                    requested_output_tokens,
                    sanitize_finish_reason(finish_reason),
                    sanitize_reasoning_tokens(reasoning_tokens),
                    output,
                    _now(),
                    attempt_id,
                ),
            )
            cost_delta = cost - Decimal(str(previous["cost"]))
            new_run_cost = _decimal_add(
                db,
                "SELECT cost FROM runs WHERE run_id=?",
                (previous["run_id"],),
                cost_delta,
            )
            db.execute(
                "UPDATE runs SET cost=?,updated_at=? WHERE run_id=?",
                (str(new_run_cost), _now(), previous["run_id"]),
            )
            new_part_cost = _decimal_add(
                db,
                "SELECT cost FROM parts WHERE run_id=? AND part_id=?",
                (previous["run_id"], previous["part_id"]),
                cost_delta,
            )
            db.execute(
                "UPDATE parts SET cost=? WHERE run_id=? AND part_id=?",
                (str(new_part_cost), previous["run_id"], previous["part_id"]),
            )
            unit_params = (previous["run_id"], previous["unit_id"], previous["generation"])
            new_unit_cost = _decimal_add(
                db,
                "SELECT cost FROM work_units WHERE run_id=? AND unit_id=? AND generation=?",
                unit_params,
                cost_delta,
            )
            db.execute(
                "UPDATE work_units SET cost=? WHERE run_id=? AND unit_id=? AND generation=?",
                (str(new_unit_cost), *unit_params),
            )

    def attempts(self, run_id: str) -> tuple[AttemptView, ...]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM attempts WHERE run_id=? ORDER BY attempt_id", (run_id,)
            ).fetchall()
        return tuple(
            AttemptView(
                attempt_id=row["attempt_id"],
                part_id=row["part_id"],
                unit_id=row["unit_id"],
                generation=row["generation"],
                revision=row["revision"],
                status=row["status"],
                model_name=row["model_name"],
                provider=row["provider"],
                cost=Decimal(str(row["cost"])),
                failure_code=row["failure_code"],
                reconciled=row["reconciled"],
            )
            for row in rows
        )

    def attempt_details(self, run_id: str) -> tuple[AttemptDetailView, ...]:
        with self._connect() as db:
            if db.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone() is None:
                raise RunNotFoundError(run_id)
            rows = db.execute(
                "SELECT * FROM attempts WHERE run_id=? ORDER BY attempt_id", (run_id,)
            ).fetchall()
        return tuple(_attempt_detail_from_row(row) for row in rows)
