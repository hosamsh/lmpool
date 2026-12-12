from __future__ import annotations

from lmpool_batch.models import BatchJobSnapshot

from lmpool_runs._semantics import _fingerprint
from lmpool_runs._shared import GenerationMismatchError, RunIntegrityError, WorkerLeaseError, _now
from lmpool_runs.repository._session import _sum_money_column
from lmpool_runs.repository.base import RepositoryBase
from lmpool_runs.views import WorkStatus


class BatchSnapshotsAggregate(RepositoryBase):
    def provider_batch_ids(self, provider: str) -> frozenset[str]:
        if not isinstance(provider, str) or not provider:
            raise ValueError("provider must be a non-empty string")
        with self._connect() as db:
            rows = db.execute("SELECT snapshot_json FROM provider_batch_jobs").fetchall()
        return frozenset(
            ref.external_batch_id
            for row in rows
            for ref in BatchJobSnapshot.from_json(str(row[0])).provider_batches
            if ref.provider == provider
        )

    def save_batch_snapshot(
        self,
        run_id: str,
        part_id: str,
        snapshot_json: str,
        *,
        expected_generation: int | None = None,
        lease_owner: str | None = None,
    ) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current_generation = self._generation(db, run_id)
            generation = current_generation if expected_generation is None else expected_generation
            if generation < 0 or generation > current_generation:
                raise GenerationMismatchError(
                    f"Run {run_id} has no generation {generation}; current generation is "
                    f"{current_generation}"
                )
            if lease_owner is not None:
                if generation != current_generation:
                    raise GenerationMismatchError(
                        f"Run {run_id} advanced from generation {generation} to "
                        f"{current_generation} before its provider snapshot was saved"
                    )
                lease = db.execute(
                    "SELECT worker_id FROM worker_leases WHERE run_id=?", (run_id,)
                ).fetchone()
                if lease is None or lease["worker_id"] != lease_owner:
                    raise WorkerLeaseError(
                        f"Worker {lease_owner} no longer owns run {run_id}; "
                        "provider snapshot was not persisted"
                    )
            db.execute(
                "INSERT INTO provider_batch_jobs(run_id,part_id,generation,snapshot_json,updated_at) "
                "VALUES(?,?,?,?,?) ON CONFLICT(run_id,part_id,generation) DO UPDATE SET "
                "snapshot_json=excluded.snapshot_json,updated_at=excluded.updated_at",
                (run_id, part_id, generation, snapshot_json, _now()),
            )

    def transient_poll_failures(
        self,
        run_id: str,
        part_id: str,
        *,
        expected_generation: int | None = None,
    ) -> int:
        with self._connect() as db:
            generation = self._generation(db, run_id, expected_generation)
            row = db.execute(
                "SELECT transient_poll_failures FROM provider_batch_jobs "
                "WHERE run_id=? AND part_id=? AND generation=?",
                (run_id, part_id, generation),
            ).fetchone()
        return 0 if row is None else int(row[0])

    def record_transient_poll_failure(
        self,
        run_id: str,
        part_id: str,
        *,
        expected_generation: int | None = None,
    ) -> int:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            generation = self._generation(db, run_id, expected_generation)
            row = db.execute(
                "UPDATE provider_batch_jobs SET updated_at=?,"
                "transient_poll_failures=transient_poll_failures+1 "
                "WHERE run_id=? AND part_id=? AND generation=? "
                "RETURNING transient_poll_failures",
                (_now(), run_id, part_id, generation),
            ).fetchone()
            if row is None:
                raise ValueError(
                    f"No stored provider batch for run {run_id} part {part_id} "
                    f"generation {generation}; poll failures are counted on the "
                    "write-ahead snapshot row"
                )
        return int(row[0])

    def reset_transient_poll_failures(
        self,
        run_id: str,
        part_id: str,
        *,
        expected_generation: int | None = None,
    ) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            generation = self._generation(db, run_id, expected_generation)
            db.execute(
                "UPDATE provider_batch_jobs SET transient_poll_failures=0,updated_at=? "
                "WHERE run_id=? AND part_id=? AND generation=?",
                (_now(), run_id, part_id, generation),
            )

    def reconcile_batch_attempts(
        self,
        run_id: str,
        part_id: str,
        snapshot: BatchJobSnapshot,
        *,
        expected_generation: int | None = None,
    ) -> None:
        providers = {ref.submission_key: ref.provider for ref in snapshot.provider_batches}
        prefix_fingerprint = _fingerprint(snapshot.request.get("messages", ()))
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current_generation = self._generation(db, run_id)
            generation = current_generation if expected_generation is None else expected_generation
            if generation < 0 or generation > current_generation:
                raise GenerationMismatchError(
                    f"Run {run_id} has no generation {generation}; current generation is "
                    f"{current_generation}"
                )
            revision = db.execute(
                "SELECT COALESCE(MAX(revision),0) FROM config_revisions "
                "WHERE run_id=? AND revision<=?",
                (run_id, generation),
            ).fetchone()[0]
            for unit in snapshot.units:
                if unit.status == "accepted":
                    accepted = unit.accepted
                    accepted_attempts = [
                        item for item in unit.attempts if item.status == "accepted"
                    ]
                    if accepted is None or len(accepted_attempts) != 1:
                        raise RunIntegrityError(
                            "accepted batch unit must have one accepted attempt/result"
                        )
                    provider = providers[accepted_attempts[0].submission_key]
                    db.execute(
                        "UPDATE work_units SET status=?,output_text=?,model_name=?,provider=?,"
                        "input_tokens=?,cached_input_tokens=?,cache_write_input_tokens=?,"
                        "output_tokens=?,failure_code=NULL "
                        "WHERE run_id=? AND unit_id=? AND generation=?",
                        (
                            WorkStatus.SUCCEEDED.value,
                            accepted.content,
                            accepted.provider_model,
                            provider,
                            accepted.usage.input_tokens,
                            accepted.usage.cached_input_tokens,
                            accepted.usage.cache_write_input_tokens,
                            accepted.usage.output_tokens,
                            run_id,
                            unit.unit_id,
                            generation,
                        ),
                    )
                for attempt in unit.attempts:
                    key = f"{generation}:{attempt.submission_key}:{attempt.custom_id}"
                    status = {
                        "accepted": WorkStatus.SUCCEEDED.value,
                        "error": WorkStatus.FAILED.value,
                        "rejected": WorkStatus.FAILED.value,
                        "submitted": WorkStatus.RUNNING.value,
                    }.get(attempt.status)
                    if status is None:
                        raise ValueError(f"Unknown batch attempt status {attempt.status!r}")
                    finished_at = None if status == WorkStatus.RUNNING.value else _now()
                    updated = db.execute(
                        "INSERT INTO attempts(run_id,part_id,unit_id,generation,revision,status,"
                        "model_name,provider,cost,failure_code,failure_message,retryable,"
                        "failure_stage,started_at,finished_at,input_tokens,cached_input_tokens,"
                        "cache_write_input_tokens,output_tokens,requested_output_tokens,finish_reason,reasoning_tokens,external_attempt_key) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                        "ON CONFLICT(run_id,generation,external_attempt_key) "
                        "WHERE external_attempt_key IS NOT NULL "
                        "DO UPDATE SET status=excluded.status,"
                        "model_name=excluded.model_name,provider=excluded.provider,cost=excluded.cost,"
                        "failure_code=excluded.failure_code,failure_message=excluded.failure_message,"
                        "retryable=excluded.retryable,failure_stage=excluded.failure_stage,"
                        "finished_at=excluded.finished_at,input_tokens=excluded.input_tokens,"
                        "cached_input_tokens=excluded.cached_input_tokens,"
                        "cache_write_input_tokens=excluded.cache_write_input_tokens,"
                        "requested_output_tokens=excluded.requested_output_tokens,"
                        "finish_reason=excluded.finish_reason,reasoning_tokens=excluded.reasoning_tokens,"
                        "output_tokens=excluded.output_tokens "
                        "WHERE excluded.status!='running' OR attempts.status='running'",
                        (
                            run_id,
                            part_id,
                            unit.unit_id,
                            generation,
                            revision,
                            status,
                            attempt.model_name,
                            providers.get(attempt.submission_key),
                            str(attempt.cost),
                            "RejectedResultError"
                            if attempt.status == "rejected"
                            else "ProviderBatchError"
                            if attempt.status == "error"
                            else None,
                            attempt.error,
                            int(attempt.status in {"rejected", "error"}),
                            "validation"
                            if attempt.status == "rejected"
                            else "provider"
                            if attempt.status == "error"
                            else None,
                            _now(),
                            finished_at,
                            attempt.usage.input_tokens,
                            attempt.usage.cached_input_tokens,
                            attempt.usage.cache_write_input_tokens,
                            attempt.usage.output_tokens,
                            attempt.requested_output_tokens,
                            attempt.finish_reason,
                            attempt.reasoning_tokens,
                            key,
                        ),
                    )
                    if status != WorkStatus.RUNNING.value and updated.rowcount:
                        db.execute(
                            "INSERT INTO forecast_observations(deployment,prefix_fingerprint,"
                            "cost,input_tokens,cached_input_tokens,cache_write_input_tokens,"
                            "output_tokens,created_at,"
                            "external_attempt_key) VALUES(?,?,?,?,?,?,?,?,?) "
                            "ON CONFLICT(external_attempt_key) WHERE external_attempt_key IS NOT NULL "
                            "DO NOTHING",
                            (
                                attempt.model_name,
                                prefix_fingerprint,
                                str(attempt.cost),
                                attempt.usage.input_tokens,
                                attempt.usage.cached_input_tokens,
                                attempt.usage.cache_write_input_tokens,
                                attempt.usage.output_tokens,
                                _now(),
                                key,
                            ),
                        )
            run_total = _sum_money_column(db, "SELECT cost FROM attempts WHERE run_id=?", (run_id,))
            db.execute(
                "UPDATE runs SET cost=?,updated_at=? WHERE run_id=?",
                (str(run_total), _now(), run_id),
            )
            part_total = _sum_money_column(
                db,
                "SELECT cost FROM attempts WHERE run_id=? AND part_id=?",
                (run_id, part_id),
            )
            db.execute(
                "UPDATE parts SET cost=? WHERE run_id=? AND part_id=?",
                (str(part_total), run_id, part_id),
            )
            unit_rows = db.execute(
                "SELECT unit_id FROM work_units WHERE run_id=? AND part_id=?",
                (run_id, part_id),
            ).fetchall()
            for unit_row in unit_rows:
                unit_id = str(unit_row[0])
                unit_total = _sum_money_column(
                    db,
                    "SELECT cost FROM attempts WHERE run_id=? AND unit_id=?",
                    (run_id, unit_id),
                )
                db.execute(
                    "UPDATE work_units SET cost=? WHERE run_id=? AND unit_id=?",
                    (str(unit_total), run_id, unit_id),
                )

    def batch_snapshot(
        self,
        run_id: str,
        part_id: str,
        *,
        expected_generation: int | None = None,
    ) -> str | None:
        with self._connect() as db:
            generation = self._generation(db, run_id, expected_generation)
            row = db.execute(
                "SELECT snapshot_json FROM provider_batch_jobs "
                "WHERE run_id=? AND part_id=? AND generation=?",
                (run_id, part_id, generation),
            ).fetchone()
        return None if row is None else str(row[0])
