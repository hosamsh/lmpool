
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

from lmpool.errors import ConfigurationError
from lmpool.planning.explanation import ForecastConfidence
from lmpool.request import Part
from lmpool.serialization import canonical_hash

from lmpool_runs._semantics import _fingerprint, _jsonable, _semantic_payload
from lmpool_runs._shared import (
    GRAPH_POOL_KIND,
    _new_run_id,
    _now,
    _part_logical_item_ids,
    _part_logical_weight,
)
from lmpool_runs.compilers import CompiledJob
from lmpool_runs.declarative import DeclarativeJobSpec
from lmpool_runs.envelope import WorkloadEnvelope
from lmpool_runs.errors import InvalidJobSpecError, LeaseConflictError, RunNotFoundError
from lmpool_runs.graph_jobs import GraphNodeBinding
from lmpool_runs.repository._session import _sum_money_columns
from lmpool_runs.repository.base import RepositoryBase
from lmpool_runs.repository.graph_jobs import existing_child, record_binding
from lmpool_runs.views import (
    DependencyEdgeView,
    FailureView,
    PartDetailView,
    RerunSelection,
    RevisionView,
    RunEvent,
    RunListView,
    RunMonitorView,
    RunStatus,
    RunView,
    WorkStatus,
    WorkUnitDetailView,
    _attempt_detail_from_row,
    _pool_model_views,
    _progress_view,
)


class _CrossAggregateSeams:
    def _recompute_run_estimates(
        self,
        db: sqlite3.Connection,
        run_id: str,
        generation: int,
    ) -> None:
        raise NotImplementedError("RunRepository assembly is missing ForecastAggregate")

    def _dependent_parts(
        self,
        db: sqlite3.Connection,
        run_id: str,
        selected: set[str],
    ) -> set[str]:
        raise NotImplementedError("RunRepository assembly is missing PartsAggregate")


class RunsAggregate(RepositoryBase, _CrossAggregateSeams):
    def create_submission(
        self,
        spec: DeclarativeJobSpec,
        compiled: CompiledJob,
        pool_kind: str,
        *,
        envelope: WorkloadEnvelope,
        pool_payload: Mapping[str, Any],
        document: Mapping[str, Any] | None = None,
        graph_binding: GraphNodeBinding | None = None,
    ) -> str:
        run_id = _new_run_id()
        now = _now()
        provenance_document = spec.raw if document is None else document
        payload = _jsonable(provenance_document)
        fingerprint = canonical_hash(payload)
        normalized_pool = _jsonable(pool_payload)
        semantic_payload = _semantic_payload(spec, normalized_pool, compiled)
        semantic = _fingerprint(semantic_payload)
        pool_fingerprint = _fingerprint(normalized_pool)
        parts = compiled.request.parts or (Part(id="result", content="", splittable=False),)
        dependency_rows = [
            (run_id, part_id, dependency)
            for part_id, needs in compiled.dependencies.items()
            for dependency in needs
        ]
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if graph_binding is not None:
                child = existing_child(db, graph_binding)
                if child is not None:
                    return child
            db.execute(
                "INSERT INTO runs(run_id,name,kind,pool_kind,status,spec_json,spec_path,resolved_json,active_pool_path,fingerprint,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    spec.name,
                    spec.kind,
                    pool_kind,
                    RunStatus.PENDING.value,
                    json.dumps(payload),
                    None if spec.document_path is None else str(spec.document_path),
                    envelope.to_json(),
                    None if spec.pool_path is None else str(spec.pool_path),
                    fingerprint,
                    now,
                    now,
                ),
            )
            db.executemany(
                "INSERT INTO parts(run_id,part_id,status,generation,input_text,logical_weight,logical_item_ids_json) VALUES(?,?,?,?,?,?,?)",
                [
                    (
                        run_id,
                        part.id,
                        WorkStatus.PENDING.value,
                        0,
                        part.content,
                        _part_logical_weight(part),
                        json.dumps(_part_logical_item_ids(part)),
                    )
                    for part in parts
                ],
            )
            db.executemany(
                "INSERT INTO work_units(run_id,unit_id,part_id,kind,status,generation,input_text) VALUES(?,?,?,?,?,?,?)",
                [
                    (
                        run_id,
                        part.id,
                        part.id,
                        "map",
                        WorkStatus.PENDING.value,
                        0,
                        part.content,
                    )
                    for part in parts
                ],
            )
            db.execute(
                "INSERT INTO config_revisions(run_id,revision,semantic_fingerprint,pool_fingerprint,pool_json,created_at) VALUES(?,?,?,?,?,?)",
                (
                    run_id,
                    0,
                    semantic,
                    pool_fingerprint,
                    json.dumps(normalized_pool, sort_keys=True),
                    now,
                ),
            )
            db.executemany(
                "INSERT INTO part_dependencies(run_id,part_id,needs_part_id) VALUES(?,?,?)",
                dependency_rows,
            )
            if graph_binding is not None:
                record_binding(db, graph_binding, run_id)
        return run_id

    def transition_run(
        self,
        run_id: str,
        status: RunStatus,
        *,
        expected_generation: int | None = None,
    ) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            generation = self._generation(db, run_id, expected_generation)
            current = db.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if current is None:
                raise RunNotFoundError(run_id)
            if current[0] == RunStatus.CANCEL_REQUESTED.value and status not in {
                RunStatus.CANCEL_REQUESTED,
                RunStatus.CANCELLED,
            }:
                return
            db.execute(
                "UPDATE runs SET status=?,updated_at=?,next_poll_at="
                "CASE WHEN ?=? THEN next_poll_at ELSE NULL END "
                "WHERE run_id=? AND generation=?",
                (
                    status.value,
                    _now(),
                    status.value,
                    RunStatus.WAITING.value,
                    run_id,
                    generation,
                ),
            )

    def record_revision(
        self,
        run_id: str,
        *,
        spec: DeclarativeJobSpec,
        pool_payload: Mapping[str, Any],
        compiled: CompiledJob,
    ) -> RevisionView:
        normalized_pool = _jsonable(pool_payload)
        semantic_payload = _semantic_payload(spec, normalized_pool, compiled)
        semantic = _fingerprint(semantic_payload)
        pool_fingerprint = _fingerprint(normalized_pool)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT COALESCE(MAX(revision),-1)+1 FROM config_revisions WHERE run_id=?",
                (run_id,),
            ).fetchone()
            revision = int(row[0])
            if revision > 0:
                previous = db.execute(
                    "SELECT semantic_fingerprint FROM config_revisions WHERE run_id=? ORDER BY revision DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
                if previous[0] != semantic:
                    raise ConfigurationError(
                        "Rerun configuration is semantically incompatible with the stored run "
                        "(job, tokenizer, splitter, schema, or policy changed)"
                    )
            created_at = _now()
            db.execute(
                "INSERT INTO config_revisions(run_id,revision,semantic_fingerprint,pool_fingerprint,pool_json,created_at) VALUES(?,?,?,?,?,?)",
                (
                    run_id,
                    revision,
                    semantic,
                    pool_fingerprint,
                    json.dumps(normalized_pool, sort_keys=True),
                    created_at,
                ),
            )
            db.execute(
                "UPDATE runs SET active_pool_path=?,updated_at=? WHERE run_id=?",
                (None if spec.pool_path is None else str(spec.pool_path), _now(), run_id),
            )
        return RevisionView(revision, semantic, pool_fingerprint, created_at)

    def revisions(self, run_id: str) -> tuple[RevisionView, ...]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT revision,semantic_fingerprint,pool_fingerprint,created_at FROM config_revisions WHERE run_id=? ORDER BY revision",
                (run_id,),
            ).fetchall()
        return tuple(
            RevisionView(
                revision=row["revision"],
                semantic_fingerprint=row["semantic_fingerprint"],
                pool_fingerprint=row["pool_fingerprint"],
                created_at=row["created_at"],
            )
            for row in rows
        )

    def initial_pool_payload(self, run_id: str) -> Mapping[str, Any]:
        with self._connect() as db:
            row = db.execute(
                "SELECT pool_json FROM config_revisions WHERE run_id=? AND revision=0",
                (run_id,),
            ).fetchone()
        if row is None:
            raise RunNotFoundError(run_id, f"Run {run_id} has no initial configuration revision")
        payload = json.loads(row[0])
        if not isinstance(payload, Mapping):
            raise ConfigurationError(f"Run {run_id} has an invalid initial pool snapshot")
        return cast(Mapping[str, Any], payload)

    def active_pool_payload(self, run_id: str) -> Mapping[str, Any]:
        with self._connect() as db:
            row = db.execute(
                "SELECT pool_json FROM config_revisions WHERE run_id=? ORDER BY revision DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        if row is None:
            raise RunNotFoundError(run_id, f"Run {run_id} has no configuration revision")
        payload = json.loads(row[0])
        if not isinstance(payload, Mapping):
            raise ConfigurationError(f"Run {run_id} has an invalid active pool snapshot")
        return cast(Mapping[str, Any], payload)

    def active_revision(self, run_id: str) -> int:
        with self._connect() as db:
            row = db.execute(
                "SELECT revision FROM config_revisions WHERE run_id=? ORDER BY revision DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        if row is None:
            raise RunNotFoundError(run_id, f"Run {run_id} has no configuration revision")
        return int(row[0])

    def envelope(self, run_id: str) -> WorkloadEnvelope:
        with self._connect() as db:
            row = db.execute("SELECT resolved_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        return WorkloadEnvelope.from_json(row[0])

    def submission_semantic_fingerprint(self, run_id: str) -> str:
        with self._connect() as db:
            row = db.execute(
                "SELECT semantic_fingerprint FROM config_revisions WHERE run_id=? AND revision=0",
                (run_id,),
            ).fetchone()
        if row is None:
            raise RunNotFoundError(run_id, f"Run {run_id} has no initial configuration revision")
        return str(row[0])

    def run(self, run_id: str) -> RunView:
        with self._connect() as db:
            row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        with self._connect() as db:
            return self._run_view(db, row)

    @staticmethod
    def _run_view(db: sqlite3.Connection, row: sqlite3.Row) -> RunView:
        remaining = _sum_money_columns(
            db,
            "SELECT estimated_cost_cold,estimated_cost_warm "
            "FROM work_units WHERE run_id=? AND status NOT IN (?,?,?,?,?)",
            (
                row["run_id"],
                WorkStatus.SUCCEEDED.value,
                WorkStatus.FAILED.value,
                WorkStatus.CANCELLED.value,
                WorkStatus.BLOCKED.value,
                WorkStatus.EXCLUDED.value,
            ),
            column_count=2,
        )
        expected = (
            None
            if row["estimated_cost_expected"] is None
            else Decimal(str(row["estimated_cost_expected"]))
        )
        cold = Decimal(str(row["estimated_cost_cold"]))
        remaining_cold = Decimal(str(remaining[0]))
        remaining_expected = (
            None
            if expected is None
            else Decimal(0)
            if cold == 0
            else expected * remaining_cold / cold
        )
        return RunView(
            run_id=row["run_id"],
            name=row["name"],
            kind=row["kind"],
            pool_kind=row["pool_kind"],
            status=RunStatus(row["status"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            generation=row["generation"],
            cost=Decimal(str(row["cost"])),
            estimated_cost_cold=cold,
            estimated_cost_warm=Decimal(str(row["estimated_cost_warm"])),
            estimated_remaining_cold=remaining_cold,
            estimated_remaining_warm=Decimal(str(remaining[1])),
            estimated_cost_expected=expected,
            estimated_remaining_expected=remaining_expected,
            forecast_sample_count=int(row["forecast_sample_count"]),
            forecast_confidence=ForecastConfidence(row["forecast_confidence"]),
        )

    def list_runs(self, *, limit: int = 100, offset: int = 0) -> RunListView:
        if limit < 1 or limit > 1000:
            raise ValueError("limit must be between 1 and 1000")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        with self._connect() as db:
            db.execute("BEGIN")
            total = int(db.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
            rows = db.execute(
                "SELECT * FROM runs ORDER BY created_at DESC,run_id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            views = tuple(self._run_view(db, row) for row in rows)
        return RunListView(views, total, limit, offset)

    def failures(self, run_id: str) -> tuple[FailureView, ...]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM attempts WHERE run_id=? AND failure_code IS NOT NULL ORDER BY attempt_id",
                (run_id,),
            ).fetchall()
            run_rows = db.execute(
                "SELECT * FROM run_failures WHERE run_id=? ORDER BY failure_id",
                (run_id,),
            ).fetchall()
        attempt_failures = tuple(
            FailureView(
                part_id=row["part_id"],
                code=row["failure_code"],
                stage=row["failure_stage"] or "execution",
                retryable=bool(row["retryable"]),
                message=row["failure_message"] or row["failure_code"],
                model_name=row["model_name"],
                provider=row["provider"],
                status_code=row["failure_status_code"],
                provider_code=row["failure_provider_code"],
                retry_after_seconds=row["failure_retry_after_seconds"],
            )
            for row in rows
        )
        recorded_failures = tuple(
            FailureView(
                part_id=row["part_id"],
                code=row["code"],
                stage=row["stage"],
                retryable=bool(row["retryable"]),
                message=row["message"],
                model_name=None,
                provider=None,
                status_code=row["status_code"],
                provider_code=row["provider_code"],
                retry_after_seconds=row["retry_after_seconds"],
            )
            for row in run_rows
        )
        return (*attempt_failures, *recorded_failures)

    def record_failure(
        self,
        run_id: str,
        *,
        code: str,
        stage: str,
        message: str,
        retryable: bool,
        part_id: str | None = None,
        expected_generation: int | None = None,
        status_code: int | None = None,
        provider_code: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._generation(db, run_id, expected_generation)
            db.execute(
                "INSERT INTO run_failures(run_id,part_id,code,stage,retryable,message,created_at,status_code,provider_code,retry_after_seconds) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    part_id,
                    code,
                    stage,
                    int(retryable),
                    message,
                    _now(),
                    status_code,
                    provider_code,
                    retry_after_seconds,
                ),
            )

    def events(
        self,
        run_id: str,
        *,
        after_sequence: int = 0,
        limit: int = 500,
    ) -> tuple[RunEvent, ...]:
        if after_sequence < 0:
            raise ValueError("after_sequence must be non-negative")
        if limit < 1 or limit > 5000:
            raise ValueError("limit must be between 1 and 5000")
        with self._connect() as db:
            if db.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone() is None:
                raise RunNotFoundError(run_id)
            rows = db.execute(
                "SELECT * FROM run_events WHERE run_id=? AND sequence>? ORDER BY sequence LIMIT ?",
                (run_id, after_sequence, limit),
            ).fetchall()
        events: list[RunEvent] = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            if not isinstance(payload, Mapping):
                raise RuntimeError(f"Run event {row['sequence']} payload is not an object")
            events.append(
                RunEvent(
                    sequence=int(row["sequence"]),
                    run_id=str(row["run_id"]),
                    generation=int(row["generation"]),
                    occurred_at=str(row["occurred_at"]),
                    kind=str(row["kind"]),
                    entity_type=str(row["entity_type"]),
                    entity_id=row["entity_id"],
                    payload=dict(payload),
                )
            )
        return tuple(events)

    def monitor(self, run_id: str) -> RunMonitorView:
        with self._connect() as db:
            db.execute("BEGIN")
            run_row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if run_row is None:
                raise RunNotFoundError(run_id)
            run = self._run_view(db, run_row)
            part_rows = db.execute(
                "SELECT * FROM parts WHERE run_id=? ORDER BY part_id", (run_id,)
            ).fetchall()
            unit_rows = db.execute(
                "SELECT * FROM work_units WHERE run_id=? ORDER BY unit_id", (run_id,)
            ).fetchall()
            attempt_rows = db.execute(
                "SELECT * FROM attempts WHERE run_id=? ORDER BY attempt_id", (run_id,)
            ).fetchall()
            part_dependency_rows = db.execute(
                "SELECT part_id,needs_part_id FROM part_dependencies WHERE run_id=? "
                "ORDER BY part_id,needs_part_id",
                (run_id,),
            ).fetchall()
            unit_dependency_rows = db.execute(
                "SELECT unit_id,needs_unit_id FROM work_dependencies WHERE run_id=? "
                "ORDER BY unit_id,needs_unit_id",
                (run_id,),
            ).fetchall()
            failure_rows = db.execute(
                "SELECT * FROM run_failures WHERE run_id=? ORDER BY failure_id", (run_id,)
            ).fetchall()
            latest_sequence = int(
                db.execute(
                    "SELECT COALESCE(MAX(sequence),0) FROM run_events WHERE run_id=?",
                    (run_id,),
                ).fetchone()[0]
            )
            pool_row = db.execute(
                "SELECT pool_json FROM config_revisions WHERE run_id=? ORDER BY revision LIMIT 1",
                (run_id,),
            ).fetchone()

        part_needs: dict[str, list[str]] = {}
        for row in part_dependency_rows:
            part_needs.setdefault(str(row["part_id"]), []).append(str(row["needs_part_id"]))
        unit_needs: dict[str, list[str]] = {}
        for row in unit_dependency_rows:
            unit_needs.setdefault(str(row["unit_id"]), []).append(str(row["needs_unit_id"]))
        parts = tuple(
            PartDetailView(
                part_id=str(row["part_id"]),
                status=WorkStatus(row["status"]),
                generation=int(row["generation"]),
                output_revision=int(row["output_revision"]),
                logical_weight=int(row["logical_weight"]),
                logical_item_ids=tuple(
                    str(item) for item in json.loads(row["logical_item_ids_json"])
                ),
                needs=tuple(part_needs.get(str(row["part_id"]), ())),
                input=str(row["input_text"]),
                output=row["output_text"],
                failure_code=row["failure_code"],
                cost=Decimal(str(row["cost"])),
            )
            for row in part_rows
        )
        work_units = tuple(
            WorkUnitDetailView(
                unit_id=str(row["unit_id"]),
                part_id=str(row["part_id"]),
                kind=str(row["kind"]),
                status=WorkStatus(row["status"]),
                generation=int(row["generation"]),
                needs=tuple(unit_needs.get(str(row["unit_id"]), ())),
                input=str(row["input_text"]),
                output=row["output_text"],
                failure_code=row["failure_code"],
                model_name=row["model_name"],
                provider=row["provider"],
                cost=Decimal(str(row["cost"])),
                input_tokens=int(row["input_tokens"]),
                cached_input_tokens=int(row["cached_input_tokens"]),
                cache_write_input_tokens=int(row["cache_write_input_tokens"]),
                output_tokens=int(row["output_tokens"]),
            )
            for row in unit_rows
        )
        attempts = tuple(_attempt_detail_from_row(row) for row in attempt_rows)
        attempt_failures = tuple(
            FailureView(
                part_id=row["part_id"],
                code=str(row["failure_code"]),
                stage=str(row["failure_stage"] or "execution"),
                retryable=bool(row["retryable"]),
                message=str(row["failure_message"] or row["failure_code"]),
                model_name=row["model_name"],
                provider=row["provider"],
            )
            for row in attempt_rows
            if row["failure_code"] is not None
        )
        recorded_failures = tuple(
            FailureView(
                part_id=row["part_id"],
                code=str(row["code"]),
                stage=str(row["stage"]),
                retryable=bool(row["retryable"]),
                message=str(row["message"]),
                model_name=None,
                provider=None,
            )
            for row in failure_rows
        )
        progress = _progress_view(run_id, parts, work_units, attempts)
        dependencies = tuple(
            DependencyEdgeView(str(row["needs_part_id"]), str(row["part_id"]), "part")
            for row in part_dependency_rows
        ) + tuple(
            DependencyEdgeView(str(row["needs_unit_id"]), str(row["unit_id"]), "work_unit")
            for row in unit_dependency_rows
        )
        pool_payload = {} if pool_row is None else json.loads(pool_row["pool_json"])
        return RunMonitorView(
            run=run,
            progress=progress,
            parts=parts,
            work_units=work_units,
            attempts=attempts,
            failures=(*attempt_failures, *recorded_failures),
            dependencies=dependencies,
            models=_pool_model_views(pool_payload),
            latest_event_sequence=latest_sequence,
        )

    def prepare(
        self,
        run_id: str,
        selection: RerunSelection = RerunSelection.FAILED,
        selected_parts: Sequence[str] = (),
        *,
        lease_owner: str | None = None,
    ) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            lease = db.execute(
                "SELECT worker_id FROM worker_leases WHERE run_id=?", (run_id,)
            ).fetchone()
            if lease is not None and lease["worker_id"] != lease_owner:
                raise LeaseConflictError(
                    f"Run {run_id} is actively owned by a worker; retry rerun after it settles"
                )
            if lease_owner is not None and (lease is None or lease["worker_id"] != lease_owner):
                raise LeaseConflictError(f"Rerun lease for {run_id} was lost before preparation")
            generation = (
                int(
                    db.execute("SELECT generation FROM runs WHERE run_id=?", (run_id,)).fetchone()[
                        0
                    ]
                )
                + 1
            )
            reset_parts: set[str]
            preserve_checkpoints = not selected_parts and selection is RerunSelection.FAILED
            if selected_parts:
                known = {
                    str(row[0])
                    for row in db.execute(
                        "SELECT part_id FROM parts WHERE run_id=?", (run_id,)
                    ).fetchall()
                }
                unknown = sorted(set(selected_parts) - known)
                if unknown:
                    raise InvalidJobSpecError("Unknown selected parts: " + ", ".join(unknown))
                excluded = {
                    str(row[0])
                    for row in db.execute(
                        "SELECT part_id FROM parts WHERE run_id=? AND status=?",
                        (run_id, WorkStatus.EXCLUDED.value),
                    ).fetchall()
                }
                if set(selected_parts) & excluded:
                    raise ConfigurationError("excluded parts require rerun-all or a new submission")
                reset_parts = self._dependent_parts(db, run_id, set(selected_parts))
                db.executemany(
                    "UPDATE parts SET status=?,generation=?,output_text=NULL,failure_code=NULL "
                    "WHERE run_id=? AND part_id=?",
                    [
                        (WorkStatus.PENDING.value, generation, run_id, part_id)
                        for part_id in sorted(reset_parts)
                    ],
                )
            elif selection is RerunSelection.ALL:
                reset_parts = {
                    str(row[0])
                    for row in db.execute(
                        "SELECT part_id FROM parts WHERE run_id=?", (run_id,)
                    ).fetchall()
                }
                db.execute(
                    "UPDATE parts SET status=?,generation=?,output_text=NULL,failure_code=NULL WHERE run_id=?",
                    (WorkStatus.PENDING.value, generation, run_id),
                )
            else:
                reset_parts = {
                    str(row[0])
                    for row in db.execute(
                        "SELECT part_id FROM parts WHERE run_id=? AND status NOT IN (?,?)",
                        (run_id, WorkStatus.SUCCEEDED.value, WorkStatus.EXCLUDED.value),
                    ).fetchall()
                }
                db.execute(
                    "UPDATE parts SET status=?,generation=?,output_text=NULL,failure_code=NULL "
                    "WHERE run_id=? AND status NOT IN (?,?)",
                    (
                        WorkStatus.PENDING.value,
                        generation,
                        run_id,
                        WorkStatus.SUCCEEDED.value,
                        WorkStatus.EXCLUDED.value,
                    ),
                )
            db.execute(
                "INSERT INTO ballots(run_id,ballot_id,part_id,generation,judge_id,"
                "match_id,candidate_a,candidate_b,presentation_order,origin_model,status,label,"
                "score,recusal_reason,payload_json,created_at) "
                "SELECT b.run_id,b.ballot_id,b.part_id,?,b.judge_id,b.match_id,"
                "b.candidate_a,b.candidate_b,b.presentation_order,b.origin_model,b.status,b.label,"
                "b.score,b.recusal_reason,b.payload_json,b.created_at "
                "FROM ballots b JOIN parts p ON p.run_id=b.run_id AND p.part_id=b.part_id "
                "AND p.generation=b.generation "
                "WHERE b.run_id=? AND p.generation!=? AND p.status=? AND p.output_text IS NOT NULL",
                (generation, run_id, generation, WorkStatus.SUCCEEDED.value),
            )
            db.execute(
                "UPDATE parts SET generation=? WHERE run_id=? AND generation!=?",
                (generation, run_id, generation),
            )
            if preserve_checkpoints:
                db.executemany(
                    "UPDATE work_units SET status=?,generation=?,output_text=NULL,"
                    "failure_code=NULL,estimated_cost_cold='0',estimated_cost_warm='0',"
                    "plan_generation=NULL WHERE run_id=? AND part_id=? "
                    "AND status!=?",
                    [
                        (
                            WorkStatus.PENDING.value,
                            generation,
                            run_id,
                            part_id,
                            WorkStatus.SUCCEEDED.value,
                        )
                        for part_id in sorted(reset_parts)
                    ],
                )
            else:
                db.executemany(
                    "UPDATE work_units SET status=?,generation=?,output_text=NULL,"
                    "failure_code=NULL,estimated_cost_cold='0',estimated_cost_warm='0',"
                    "plan_generation=NULL WHERE run_id=? AND part_id=?",
                    [
                        (WorkStatus.PENDING.value, generation, run_id, part_id)
                        for part_id in sorted(reset_parts)
                    ],
                )
            db.execute(
                "UPDATE runs SET generation=?,status=?,updated_at=?,next_poll_at=NULL,"
                "estimated_cost_expected=NULL,forecast_sample_count=0,"
                "forecast_confidence='none' "
                "WHERE run_id=?",
                (generation, RunStatus.PENDING.value, _now(), run_id),
            )
            self._recompute_run_estimates(db, run_id, generation)
            if (
                db.execute("SELECT pool_kind FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
                == GRAPH_POOL_KIND
            ):
                db.execute(
                    "INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json) VALUES(?,?,?,?,?,?,?)",
                    (
                        run_id,
                        generation,
                        _now(),
                        "graph.reset",
                        "run",
                        run_id,
                        json.dumps(
                            {
                                "preserve_checkpoints": preserve_checkpoints,
                                "parts": sorted(reset_parts),
                            }
                        ),
                    ),
                )

    def spec_json(self, run_id: str) -> Mapping[str, Any]:
        with self._connect() as db:
            row = db.execute("SELECT spec_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        return json.loads(row[0])

    def spec_path(self, run_id: str) -> Path | None:
        with self._connect() as db:
            row = db.execute("SELECT spec_path FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        return None if row[0] is None else Path(row[0])

    def active_pool_path(self, run_id: str) -> Path | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT active_pool_path FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        return None if row[0] is None else Path(row[0])

    def runnable(self) -> tuple[str, ...]:
        statuses = tuple(
            status.value
            for status in (
                RunStatus.PENDING,
                RunStatus.PLANNING,
                RunStatus.READY,
                RunStatus.RUNNING,
                RunStatus.CANCEL_REQUESTED,
            )
        )
        with self._connect() as db:
            rows = db.execute(
                "SELECT run_id FROM runs WHERE status IN (?,?,?,?,?) OR "
                "(status=? AND (next_poll_at IS NULL OR next_poll_at<=?)) ORDER BY created_at",
                (*statuses, RunStatus.WAITING.value, _now()),
            ).fetchall()
        return tuple(row[0] for row in rows)

    def defer(
        self,
        run_id: str,
        delay_seconds: float,
        *,
        expected_generation: int | None = None,
    ) -> None:
        if delay_seconds < 0:
            raise ValueError("delay_seconds must be non-negative")
        next_poll = (datetime.now(UTC) + timedelta(seconds=delay_seconds)).isoformat()
        with self._connect() as db:
            generation = self._generation(db, run_id, expected_generation)
            cursor = db.execute(
                "UPDATE runs SET next_poll_at=?,updated_at=? WHERE run_id=? AND generation=?",
                (next_poll, _now(), run_id, generation),
            )
            if cursor.rowcount != 1:
                raise RunNotFoundError(run_id)

    def reconcile_interrupted(self, run_id: str, *, expected_generation: int | None = None) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            generation = self._generation(db, run_id, expected_generation)
            db.execute(
                "UPDATE attempts SET status=?,failure_code=?,failure_message=?,retryable=1,"
                "reconciled=?,finished_at=? WHERE run_id=? AND generation=? AND status=? "
                "AND external_attempt_key IS NULL",
                (
                    WorkStatus.FAILED.value,
                    "process_lost_in_flight",
                    "online attempt was in flight when its worker stopped; provider outcome, "
                    "usage and cost are unknown (recorded zeros do not establish zero spend)",
                    "retried",
                    _now(),
                    run_id,
                    generation,
                    WorkStatus.RUNNING.value,
                ),
            )
            db.execute(
                "UPDATE parts SET status=? WHERE run_id=? AND generation=? AND status=? "
                "AND NOT EXISTS ("
                "SELECT 1 FROM provider_batch_jobs batch WHERE batch.run_id=parts.run_id "
                "AND batch.part_id=parts.part_id AND batch.generation=parts.generation)",
                (
                    WorkStatus.PENDING.value,
                    run_id,
                    generation,
                    WorkStatus.RUNNING.value,
                ),
            )
