
from __future__ import annotations

import sqlite3
from decimal import Decimal
from typing import Any, Literal

from lmpool.execution.units import Assignment
from lmpool.planning.explanation import CostForecast, ForecastConfidence
from lmpool.planning.plan import ExecutionPlan
from lmpool.response import Usage

from lmpool_runs._shared import GenerationMismatchError, _now, _prompt_prefix_fingerprint
from lmpool_runs.repository._session import _sum_money_columns
from lmpool_runs.repository.base import RepositoryBase


class ForecastAggregate(RepositoryBase):
    def record_plan_cost(
        self,
        run_id: str,
        plan: ExecutionPlan,
        *,
        forecast: CostForecast | None = None,
        expected_generation: int | None = None,
    ) -> None:
        with self._connect() as db:
            self._generation(db, run_id, expected_generation)
            db.execute(
                "UPDATE runs SET estimated_cost_cold=?,estimated_cost_warm=?,updated_at=? WHERE run_id=?",
                (
                    str(plan.estimated_cost_max),
                    str(plan.estimated_cost_warm_max),
                    _now(),
                    run_id,
                ),
            )
            self._write_forecast(db, run_id, forecast, generation=None, mode="replace")

    def record_graph_plan_cost(
        self,
        run_id: str,
        unit_id: str,
        plan: ExecutionPlan,
        *,
        forecast: CostForecast | None,
        expected_generation: int,
    ) -> bool:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._generation(db, run_id, expected_generation)
            cursor = db.execute(
                "UPDATE work_units SET estimated_cost_cold=?,estimated_cost_warm=?,"
                "plan_generation=? WHERE run_id=? AND unit_id=? AND generation=? "
                "AND (plan_generation IS NULL OR plan_generation!=?)",
                (
                    str(plan.estimated_cost_max),
                    str(plan.estimated_cost_warm_max),
                    expected_generation,
                    run_id,
                    unit_id,
                    expected_generation,
                    expected_generation,
                ),
            )
            if cursor.rowcount == 0:
                row = db.execute(
                    "SELECT generation,plan_generation FROM work_units "
                    "WHERE run_id=? AND unit_id=?",
                    (run_id, unit_id),
                ).fetchone()
                if row is None:
                    raise RuntimeError(f"Plan references unknown work unit {unit_id!r}")
                if int(row["generation"]) != expected_generation:
                    raise GenerationMismatchError(
                        f"Work unit {unit_id!r} no longer belongs to generation "
                        f"{expected_generation}"
                    )
                return False
            self._recompute_run_estimates(db, run_id, expected_generation)
            retained_prior_generation = db.execute(
                "SELECT 1 FROM work_units WHERE run_id=? AND generation!=? LIMIT 1",
                (run_id, expected_generation),
            ).fetchone()
            if retained_prior_generation is not None:
                self._write_forecast(
                    db, run_id, None, generation=expected_generation, mode="replace"
                )
            else:
                self._write_forecast(
                    db,
                    run_id,
                    forecast,
                    generation=expected_generation,
                    mode="add",
                )
            return True

    @staticmethod
    def _write_forecast(
        db: sqlite3.Connection,
        run_id: str,
        forecast: CostForecast | None,
        *,
        generation: int | None,
        mode: Literal["replace", "add"],
    ) -> None:
        where = "WHERE run_id=?"
        params: tuple[Any, ...] = (run_id,)
        if generation is not None:
            where += " AND generation=?"
            params = (run_id, generation)
        if forecast is None:
            db.execute(
                f"UPDATE runs SET estimated_cost_expected=NULL,"
                f"forecast_sample_count=0,forecast_confidence=? {where}",
                (ForecastConfidence.NONE.value, *params),
            )
            return
        if mode == "replace":
            expected_text = str(forecast.expected_cost)
            samples = forecast.sample_count
        else:
            row = db.execute(
                f"SELECT estimated_cost_expected,forecast_sample_count FROM runs {where}",
                params,
            ).fetchone()
            existing_expected = Decimal(str(row[0])) if row and row[0] is not None else Decimal(0)
            existing_samples = int(row[1]) if row and row[1] is not None else 0
            expected_text = str(existing_expected + forecast.expected_cost)
            samples = existing_samples + forecast.sample_count
        db.execute(
            f"UPDATE runs SET estimated_cost_expected=?,forecast_sample_count=?,"
            f"forecast_confidence=? {where}",
            (expected_text, samples, forecast.confidence.value, *params),
        )

    @staticmethod
    def _recompute_run_estimates(db: sqlite3.Connection, run_id: str, generation: int) -> None:
        totals = _sum_money_columns(
            db,
            "SELECT estimated_cost_cold,estimated_cost_warm FROM work_units WHERE run_id=?",
            (run_id,),
            column_count=2,
        )
        cursor = db.execute(
            "UPDATE runs SET estimated_cost_cold=?,estimated_cost_warm=?,updated_at=? "
            "WHERE run_id=? AND generation=?",
            (str(totals[0]), str(totals[1]), _now(), run_id, generation),
        )
        if cursor.rowcount != 1:
            raise GenerationMismatchError(
                f"Run {run_id} advanced from generation {generation} while estimates were recorded"
            )

    def observe_forecast(self, assignment: Assignment, usage: Usage, cost: Decimal) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO forecast_observations(deployment,prefix_fingerprint,cost,"
                "input_tokens,cached_input_tokens,cache_write_input_tokens,output_tokens,"
                "created_at) VALUES(?,?,?,?,?,?,?,?)",
                (
                    assignment.model_spec.name,
                    _prompt_prefix_fingerprint(assignment.work_unit.messages),
                    str(cost),
                    usage.input_tokens,
                    usage.cached_input_tokens,
                    usage.cache_write_input_tokens,
                    usage.output_tokens,
                    _now(),
                ),
            )

    def forecast(self, plan: ExecutionPlan) -> CostForecast | None:
        units = {unit.id: unit for unit in (*plan.work_units, *plan.reduce_units)}
        expected = Decimal(0)
        sample_counts: list[int] = []
        with self._connect() as db:
            for unit_id in plan.all_unit_ids:
                candidates = plan.assignments_for(unit_id)
                unit = units.get(unit_id)
                if not candidates or unit is None:
                    continue
                primary = candidates[0]
                rows = db.execute(
                    "SELECT cost FROM forecast_observations "
                    "WHERE deployment=? AND prefix_fingerprint=?",
                    (
                        primary.model_name,
                        _prompt_prefix_fingerprint(unit.messages),
                    ),
                ).fetchall()
                if not rows:
                    return None
                total = sum((Decimal(str(row[0])) for row in rows), start=Decimal(0))
                sample_counts.append(len(rows))
                expected += total / Decimal(len(rows))
        if not sample_counts:
            return None
        samples = min(sample_counts)
        confidence = (
            ForecastConfidence.HIGH
            if samples >= 50
            else ForecastConfidence.MEDIUM
            if samples >= 10
            else ForecastConfidence.LOW
        )
        return CostForecast(expected, samples, confidence)
