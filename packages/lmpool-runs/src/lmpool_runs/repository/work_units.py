
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from decimal import Decimal

from lmpool.config import parse_pool_config
from lmpool.contracts import AcceptedUnit
from lmpool.costing import estimate_cost
from lmpool.planning.plan import ExecutionPlan
from lmpool.response import Usage

from lmpool_runs._shared import RunIntegrityError
from lmpool_runs.errors import RunNotFoundError
from lmpool_runs.repository._session import _decimal_add
from lmpool_runs.repository.base import RepositoryBase
from lmpool_runs.views import WorkStatus, WorkUnitDetailView, WorkUnitView


class WorkUnitsAggregate(RepositoryBase):
    def completed_checkpoints(
        self, run_id: str, unit_ids: Sequence[str]
    ) -> tuple[AcceptedUnit, ...]:
        checkpoints: list[AcceptedUnit] = []
        with self._connect() as db:
            db.execute("BEGIN")
            initial = db.execute(
                "SELECT semantic_fingerprint FROM config_revisions WHERE run_id=? AND revision=0",
                (run_id,),
            ).fetchone()
            if initial is None:
                raise RunNotFoundError(
                    run_id, f"Run {run_id} has no initial configuration revision"
                )
            for unit_id in unit_ids:
                unit = db.execute(
                    "SELECT * FROM work_units WHERE run_id=? AND unit_id=? AND status=? AND output_text IS NOT NULL",
                    (run_id, unit_id, WorkStatus.SUCCEEDED.value),
                ).fetchone()
                if unit is None:
                    continue
                attempt = db.execute(
                    "SELECT * FROM attempts WHERE run_id=? AND unit_id=? AND generation=? AND status=? ORDER BY attempt_id DESC LIMIT 1",
                    (run_id, unit_id, unit["generation"], WorkStatus.SUCCEEDED.value),
                ).fetchone()
                if attempt is None:
                    raise RunIntegrityError(
                        f"Checkpoint {unit_id!r} has no successful attempt evidence"
                    )
                fields = (
                    "part_id",
                    "output_text",
                    "provider",
                    "input_tokens",
                    "cached_input_tokens",
                    "cache_write_input_tokens",
                    "output_tokens",
                )
                if any(unit[field] != attempt[field] for field in fields):
                    raise RunIntegrityError(
                        f"Checkpoint {unit_id!r} conflicts with its successful attempt evidence"
                    )
                revision = db.execute(
                    "SELECT pool_json FROM config_revisions WHERE run_id=? AND revision=?",
                    (run_id, attempt["revision"]),
                ).fetchone()
                if revision is None:
                    raise RunIntegrityError(
                        f"Checkpoint {unit_id!r} is missing its accepted pool revision"
                    )
                config = parse_pool_config(
                    json.loads(revision["pool_json"]),
                    source="checkpoint pool revision",
                    interpolate_env=False,
                )
                model = next(
                    (model for model in config.models if model.name == attempt["model_name"]), None
                )
                if model is None or model.provider != attempt["provider"]:
                    raise RunIntegrityError(
                        f"Checkpoint {unit_id!r} model identity conflicts with its accepted pool revision"
                    )
                usage = Usage(
                    input_tokens=unit["input_tokens"],
                    cached_input_tokens=unit["cached_input_tokens"],
                    cache_write_input_tokens=unit["cache_write_input_tokens"],
                    output_tokens=unit["output_tokens"],
                )
                cost = Decimal(str(attempt["cost"]))
                expected_cost = estimate_cost(
                    model.pricing,
                    input_tokens=usage.input_tokens,
                    cached_input_tokens=usage.cached_input_tokens,
                    cache_write_input_tokens=usage.cache_write_input_tokens,
                    output_tokens=usage.output_tokens,
                )
                if not cost.is_finite() or cost != expected_cost:
                    raise RunIntegrityError(
                        f"Checkpoint {unit_id!r} cost conflicts with its accepted pool revision"
                    )
                if not unit["model_name"]:
                    raise RunIntegrityError(
                        f"Checkpoint {unit_id!r} has no actual provider model identity"
                    )
                checkpoints.append(
                    AcceptedUnit(
                        unit_id=unit_id,
                        model_name=model.name,
                        provider_model=unit["model_name"],
                        provider=model.provider,
                        content=unit["output_text"],
                        usage=usage,
                        cost=cost,
                        part_id=unit["part_id"],
                        semantic_identity=str(initial[0]),
                        metadata={
                            "restored_checkpoint": True,
                            "attempt_id": attempt["attempt_id"],
                            "revision": attempt["revision"],
                        },
                    )
                )
        return tuple(checkpoints)

    def store_plan(
        self,
        run_id: str,
        plan: ExecutionPlan,
        *,
        expected_generation: int | None = None,
    ) -> None:
        with self._connect() as db:
            generation = self._generation(db, run_id, expected_generation)
        planned_ids = set(plan.all_unit_ids)
        costs: dict[str, tuple[Decimal, Decimal]] = {}
        for assignment in plan.assignments:
            unit_id = assignment.unit_id
            if unit_id not in planned_ids:
                continue
            previous = costs.get(unit_id)
            costs[unit_id] = (
                assignment.estimated_cost_cold
                if previous is None
                else max(previous[0], assignment.estimated_cost_cold),
                assignment.estimated_cost_warm
                if previous is None
                else max(previous[1], assignment.estimated_cost_warm),
            )
        units: list[tuple[str, str, str, str, str, int, str, str, str]] = [
            (
                run_id,
                unit.id,
                unit.part_id or "result",
                unit.kind,
                WorkStatus.PENDING.value,
                generation,
                unit.content or "",
                str(costs.get(unit.id, (Decimal(0), Decimal(0)))[0]),
                str(costs.get(unit.id, (Decimal(0), Decimal(0)))[1]),
            )
            for unit in plan.work_units
        ]
        units.extend(
            (
                run_id,
                unit.id,
                unit.part_id,
                unit.kind,
                WorkStatus.BLOCKED.value,
                generation,
                "",
                str(costs.get(unit.id, (Decimal(0), Decimal(0)))[0]),
                str(costs.get(unit.id, (Decimal(0), Decimal(0)))[1]),
            )
            for unit in plan.reduce_units
        )
        dependencies = [
            (run_id, unit.id, dependency)
            for unit in plan.reduce_units
            for dependency in unit.chunk_unit_ids
        ]
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._generation(db, run_id, generation)
            db.execute("DELETE FROM work_dependencies WHERE run_id=?", (run_id,))
            planned_ids = {unit[1] for unit in units}
            obsolete = [
                str(row[0])
                for row in db.execute(
                    "SELECT unit_id FROM work_units WHERE run_id=? AND status=?",
                    (run_id, WorkStatus.PENDING.value),
                ).fetchall()
                if str(row[0]) not in planned_ids
            ]
            db.executemany(
                "DELETE FROM work_units WHERE run_id=? AND unit_id=?",
                [(run_id, unit_id) for unit_id in obsolete],
            )
            db.executemany(
                """INSERT INTO work_units(
                    run_id,unit_id,part_id,kind,status,generation,input_text,
                    estimated_cost_cold,estimated_cost_warm
                ) VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(run_id,unit_id) DO UPDATE SET
                    part_id=excluded.part_id,
                    kind=excluded.kind,
                    input_text=excluded.input_text,
                    estimated_cost_cold=excluded.estimated_cost_cold,
                    estimated_cost_warm=excluded.estimated_cost_warm,
                    generation=CASE
                        WHEN work_units.status IN (?,?) THEN work_units.generation
                        ELSE excluded.generation
                    END,
                    status=CASE
                        WHEN work_units.status IN (?,?) THEN work_units.status
                        ELSE excluded.status
                    END,
                    output_text=CASE
                        WHEN work_units.status IN (?,?) THEN work_units.output_text
                        ELSE NULL
                    END,
                    failure_code=CASE
                        WHEN work_units.status IN (?,?) THEN NULL
                        ELSE work_units.failure_code
                    END""",
                [
                    (
                        *unit,
                        WorkStatus.SUCCEEDED.value,
                        WorkStatus.EXCLUDED.value,
                        WorkStatus.SUCCEEDED.value,
                        WorkStatus.EXCLUDED.value,
                        WorkStatus.SUCCEEDED.value,
                        WorkStatus.EXCLUDED.value,
                        WorkStatus.SUCCEEDED.value,
                        WorkStatus.EXCLUDED.value,
                    )
                    for unit in units
                ],
            )
            db.executemany(
                "INSERT INTO work_dependencies(run_id,unit_id,needs_unit_id) VALUES(?,?,?)",
                dependencies,
            )

    def record_completed_unit(
        self,
        run_id: str,
        unit: AcceptedUnit,
        *,
        expected_generation: int | None = None,
    ) -> None:
        unit_id = unit.unit_id
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            generation = self._generation(db, run_id, expected_generation)
            if unit.semantic_identity is not None:
                row = db.execute(
                    "SELECT semantic_fingerprint FROM config_revisions "
                    "WHERE run_id=? AND revision=0",
                    (run_id,),
                ).fetchone()
                if row is None:
                    raise RunNotFoundError(
                        run_id, f"Run {run_id} has no initial configuration revision"
                    )
                if unit.semantic_identity != str(row[0]):
                    raise RunIntegrityError(
                        f"checkpoint semantic identity for run {run_id} does not match "
                        "the accepted workload"
                    )
            accounted = db.execute(
                "SELECT 1 FROM attempts WHERE run_id=? AND unit_id=? AND generation=? LIMIT 1",
                (run_id, unit_id, generation),
            ).fetchone()
            new_cost = _decimal_add(
                db,
                "SELECT cost FROM work_units WHERE run_id=? AND unit_id=? AND generation=?",
                (run_id, unit_id, generation),
                Decimal(0) if accounted is not None else unit.cost,
            )
            cursor = db.execute(
                "UPDATE work_units SET status=?,output_text=?,model_name=?,provider=?,"
                "cost=?,input_tokens=?,cached_input_tokens=?,cache_write_input_tokens=?,"
                "output_tokens=?,failure_code=NULL WHERE run_id=? AND unit_id=? AND generation=?",
                (
                    WorkStatus.SUCCEEDED.value,
                    unit.content,
                    unit.provider_model,
                    unit.provider,
                    str(new_cost),
                    unit.usage.input_tokens,
                    unit.usage.cached_input_tokens,
                    unit.usage.cache_write_input_tokens,
                    unit.usage.output_tokens,
                    run_id,
                    unit_id,
                    generation,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(f"Completed unknown work unit {unit_id!r} for run {run_id}")
            db.execute(
                "UPDATE work_units SET status=? WHERE run_id=? AND generation=? AND status=? "
                "AND NOT EXISTS (SELECT 1 FROM work_dependencies d JOIN work_units needed "
                "ON needed.run_id=d.run_id AND needed.unit_id=d.needs_unit_id "
                "WHERE d.run_id=work_units.run_id AND d.unit_id=work_units.unit_id "
                "AND needed.status != ?)",
                (
                    WorkStatus.READY.value,
                    run_id,
                    generation,
                    WorkStatus.BLOCKED.value,
                    WorkStatus.SUCCEEDED.value,
                ),
            )

    def progress_counts(
        self, run_id: str
    ) -> tuple[
        str,
        Mapping[WorkStatus, int],
        Mapping[WorkStatus, int],
        Mapping[str, int],
        int,
        int,
        int,
    ]:
        with self._connect() as db:
            run = db.execute("SELECT kind FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if run is None:
                raise RunNotFoundError(run_id)
            rows = db.execute(
                "SELECT 'part' AS entity,status,COUNT(*) AS total FROM parts "
                "WHERE run_id=? GROUP BY status UNION ALL "
                "SELECT 'unit',status,COUNT(*) FROM work_units WHERE run_id=? GROUP BY status "
                "UNION ALL SELECT 'attempt',status,COUNT(*) FROM attempts "
                "WHERE run_id=? GROUP BY status",
                (run_id, run_id, run_id),
            ).fetchall()
            weights = db.execute(
                "SELECT COALESCE(SUM(logical_weight),0),"
                "COALESCE(SUM(CASE WHEN status IN (?,?,?,?,?) THEN logical_weight ELSE 0 END),0),"
                "COALESCE(SUM(CASE WHEN status=? THEN logical_weight ELSE 0 END),0) "
                "FROM parts WHERE run_id=?",
                (
                    WorkStatus.SUCCEEDED.value,
                    WorkStatus.FAILED.value,
                    WorkStatus.CANCELLED.value,
                    WorkStatus.BLOCKED.value,
                    WorkStatus.EXCLUDED.value,
                    WorkStatus.SUCCEEDED.value,
                    run_id,
                ),
            ).fetchone()
        part_counts = {status: 0 for status in WorkStatus}
        unit_counts = {status: 0 for status in WorkStatus}
        attempt_counts: dict[str, int] = {}
        for row in rows:
            if row["entity"] == "part":
                part_counts[WorkStatus(row["status"])] = row["total"]
            elif row["entity"] == "unit":
                unit_counts[WorkStatus(row["status"])] = row["total"]
            else:
                attempt_counts[row["status"]] = row["total"]
        return (
            str(run["kind"]),
            part_counts,
            unit_counts,
            attempt_counts,
            int(weights[0]),
            int(weights[1]),
            int(weights[2]),
        )

    def work_units(self, run_id: str) -> tuple[WorkUnitView, ...]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM work_units WHERE run_id=? ORDER BY unit_id", (run_id,)
            ).fetchall()
            dependency_rows = db.execute(
                "SELECT unit_id,needs_unit_id FROM work_dependencies WHERE run_id=? ORDER BY needs_unit_id",
                (run_id,),
            ).fetchall()
        dependencies: dict[str, list[str]] = {}
        for row in dependency_rows:
            dependencies.setdefault(row["unit_id"], []).append(row["needs_unit_id"])
        return tuple(
            WorkUnitView(
                unit_id=row["unit_id"],
                part_id=row["part_id"],
                kind=row["kind"],
                status=WorkStatus(row["status"]),
                generation=row["generation"],
                needs=tuple(dependencies.get(row["unit_id"], ())),
                output=row["output_text"],
                failure_code=row["failure_code"],
                model_name=row["model_name"],
                provider=row["provider"],
                cost=Decimal(str(row["cost"])),
                input_tokens=row["input_tokens"],
                cached_input_tokens=row["cached_input_tokens"],
                cache_write_input_tokens=row["cache_write_input_tokens"],
                output_tokens=row["output_tokens"],
            )
            for row in rows
        )

    def work_unit_details(self, run_id: str) -> tuple[WorkUnitDetailView, ...]:
        return tuple(
            WorkUnitDetailView(
                unit_id=item.unit_id,
                part_id=item.part_id,
                kind=item.kind,
                status=item.status,
                generation=item.generation,
                needs=item.needs,
                input=self._work_unit_input(run_id, item.unit_id),
                output=item.output,
                failure_code=item.failure_code,
                model_name=item.model_name,
                provider=item.provider,
                cost=item.cost,
                input_tokens=item.input_tokens,
                cached_input_tokens=item.cached_input_tokens,
                cache_write_input_tokens=item.cache_write_input_tokens,
                output_tokens=item.output_tokens,
            )
            for item in self.work_units(run_id)
        )

    def _work_unit_input(self, run_id: str, unit_id: str) -> str:
        with self._connect() as db:
            row = db.execute(
                "SELECT input_text FROM work_units WHERE run_id=? AND unit_id=?",
                (run_id, unit_id),
            ).fetchone()
        if row is None:
            raise RunNotFoundError(run_id, f"Run {run_id} has no work unit {unit_id!r}")
        return str(row[0])
