
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from decimal import Decimal

from lmpool.errors import ConfigurationError

from lmpool_runs._shared import GenerationMismatchError, _now
from lmpool_runs.ballots import BallotRecord
from lmpool_runs.errors import RunNotFoundError
from lmpool_runs.repository.ballots import _insert_ballots
from lmpool_runs.repository.base import RepositoryBase
from lmpool_runs.views import PartDetailView, PartView, WorkStatus


class PartsAggregate(RepositoryBase):
    def set_part_dependencies(
        self,
        run_id: str,
        dependencies: Mapping[str, tuple[str, ...]],
    ) -> None:
        rows = [
            (run_id, part_id, dependency)
            for part_id, needs in dependencies.items()
            for dependency in needs
        ]
        with self._connect() as db:
            db.execute("DELETE FROM part_dependencies WHERE run_id=?", (run_id,))
            db.executemany(
                "INSERT INTO part_dependencies(run_id,part_id,needs_part_id) VALUES(?,?,?)",
                rows,
            )

    def part_dependencies(self, run_id: str) -> Mapping[str, tuple[str, ...]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT part_id,needs_part_id FROM part_dependencies WHERE run_id=? ORDER BY needs_part_id",
                (run_id,),
            ).fetchall()
        result: dict[str, list[str]] = {}
        for row in rows:
            result.setdefault(str(row["part_id"]), []).append(str(row["needs_part_id"]))
        return {part_id: tuple(needs) for part_id, needs in result.items()}

    def transition_part(
        self,
        run_id: str,
        part_id: str,
        status: WorkStatus,
        *,
        output: str | None = None,
        failure_code: str | None = None,
        cost: Decimal | None = None,
        expected_generation: int | None = None,
        ballots: Sequence[BallotRecord] = (),
    ) -> None:
        if ballots and (status is not WorkStatus.SUCCEEDED or output is None):
            raise ConfigurationError("ballots are recorded only with an accepted part output")
        with self._connect() as db:
            generation = self._generation(db, run_id, expected_generation)
            cursor = db.execute(
                "UPDATE parts SET status=?,output_text=COALESCE(?,output_text),failure_code=?,"
                "cost=CASE WHEN EXISTS (SELECT 1 FROM attempts WHERE attempts.run_id=parts.run_id "
                "AND attempts.part_id=parts.part_id) THEN cost ELSE COALESCE(?,cost) END,"
                "output_revision=output_revision+? "
                "WHERE run_id=? AND part_id=? AND generation=?",
                (
                    status.value,
                    output,
                    failure_code,
                    None if cost is None else str(cost),
                    int(status is WorkStatus.SUCCEEDED and output is not None),
                    run_id,
                    part_id,
                    generation,
                ),
            )
            if cursor.rowcount != 1:
                raise GenerationMismatchError(
                    f"Part {part_id!r} no longer belongs to generation {generation}"
                )
            db.execute(
                "UPDATE work_units SET status=?,output_text=COALESCE(?,output_text),"
                "failure_code=?,cost=CASE WHEN EXISTS (SELECT 1 FROM attempts "
                "WHERE attempts.run_id=work_units.run_id AND attempts.unit_id=work_units.unit_id) "
                "THEN cost ELSE COALESCE(?,cost) END WHERE run_id=? AND part_id=? "
                "AND kind IN ('map','part','single') AND generation=? AND status!=?",
                (
                    status.value,
                    output,
                    failure_code,
                    None if cost is None else str(cost),
                    run_id,
                    part_id,
                    generation,
                    WorkStatus.SUCCEEDED.value,
                ),
            )
            db.execute(
                "UPDATE runs SET updated_at=? WHERE run_id=? AND generation=?",
                (_now(), run_id, generation),
            )
            _insert_ballots(db, run_id, generation, part_id, ballots)

    def parts(self, run_id: str) -> tuple[PartView, ...]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM parts WHERE run_id=? ORDER BY part_id", (run_id,)
            ).fetchall()
        return tuple(
            PartView(
                part_id=row["part_id"],
                status=WorkStatus(row["status"]),
                generation=row["generation"],
                output_revision=row["output_revision"],
                output=row["output_text"],
                failure_code=row["failure_code"],
                cost=Decimal(str(row["cost"])),
            )
            for row in rows
        )

    def part_details(self, run_id: str) -> tuple[PartDetailView, ...]:
        with self._connect() as db:
            if db.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone() is None:
                raise RunNotFoundError(run_id)
            rows = db.execute(
                "SELECT * FROM parts WHERE run_id=? ORDER BY part_id", (run_id,)
            ).fetchall()
            dependency_rows = db.execute(
                "SELECT part_id,needs_part_id FROM part_dependencies WHERE run_id=? "
                "ORDER BY needs_part_id",
                (run_id,),
            ).fetchall()
        dependencies: dict[str, list[str]] = {}
        for row in dependency_rows:
            dependencies.setdefault(str(row["part_id"]), []).append(str(row["needs_part_id"]))
        return tuple(
            PartDetailView(
                part_id=str(row["part_id"]),
                status=WorkStatus(row["status"]),
                generation=int(row["generation"]),
                output_revision=int(row["output_revision"]),
                logical_weight=int(row["logical_weight"]),
                logical_item_ids=tuple(
                    str(item) for item in json.loads(row["logical_item_ids_json"])
                ),
                needs=tuple(dependencies.get(str(row["part_id"]), ())),
                input=str(row["input_text"]),
                output=row["output_text"],
                failure_code=row["failure_code"],
                cost=Decimal(str(row["cost"])),
            )
            for row in rows
        )

    @staticmethod
    def _dependent_parts(db: sqlite3.Connection, run_id: str, selected: set[str]) -> set[str]:
        rows = db.execute(
            "SELECT part_id,needs_part_id FROM part_dependencies WHERE run_id=?",
            (run_id,),
        ).fetchall()
        dependents: dict[str, set[str]] = {}
        for row in rows:
            dependents.setdefault(str(row["needs_part_id"]), set()).add(str(row["part_id"]))
        pending = list(selected)
        result = set(selected)
        while pending:
            for dependent in dependents.get(pending.pop(), ()):
                if dependent not in result:
                    result.add(dependent)
                    pending.append(dependent)
        return result
