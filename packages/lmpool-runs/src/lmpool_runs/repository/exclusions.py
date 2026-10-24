
from __future__ import annotations

import json
from collections.abc import Mapping

from lmpool.errors import ConfigurationError
from lmpool.serialization import canonical_hash

from lmpool_runs._shared import WorkerLeaseError, _now
from lmpool_runs.repository.base import RepositoryBase
from lmpool_runs.stopping import (
    AcceptedResultEvidence,
    AcceptedResultTarget,
    ExclusionReason,
    ExclusionView,
)
from lmpool_runs.views import WorkStatus


class ExclusionsAggregate(RepositoryBase):
    def exclude_pending(
        self,
        run_id: str,
        target: AcceptedResultTarget,
        *,
        expected_generation: int,
        lease_owner: str,
    ) -> bool:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            generation = self._generation(db, run_id, expected_generation)
            lease = db.execute(
                "SELECT worker_id FROM worker_leases WHERE run_id=?", (run_id,)
            ).fetchone()
            if lease is None or lease["worker_id"] != lease_owner:
                raise WorkerLeaseError(f"Worker {lease_owner} no longer owns run {run_id}")
            rows = db.execute(
                "SELECT part_id,status,output_text,output_revision FROM parts "
                "WHERE run_id=? ORDER BY part_id",
                (run_id,),
            ).fetchall()
            known = {str(row["part_id"]) for row in rows}
            if not set(target.part_ids).issubset(known):
                raise ConfigurationError("accepted target references an unknown durable part")
            eligible = set(target.part_ids)
            accepted = tuple(
                AcceptedResultEvidence(
                    str(row["part_id"]),
                    int(row["output_revision"]),
                    canonical_hash(row["output_text"]),
                )
                for row in rows
                if row["part_id"] in eligible
                and row["status"] == WorkStatus.SUCCEEDED.value
                and row["output_text"] is not None
            )
            if len(accepted) < target.count:
                return False
            runnable = {WorkStatus.PENDING.value, WorkStatus.READY.value, WorkStatus.RUNNING.value}
            pending = tuple(str(row["part_id"]) for row in rows if row["status"] in runnable)
            stamp = _now()
            for part_id in pending:
                evidence = ExclusionView(
                    part_id,
                    generation,
                    generation,
                    ExclusionReason.ACCEPTED_TARGET_MET,
                    target,
                    accepted,
                    stamp,
                )
                db.execute(
                    "UPDATE parts SET status=?,output_text=NULL,failure_code=NULL "
                    "WHERE run_id=? AND part_id=? AND generation=?",
                    (WorkStatus.EXCLUDED.value, run_id, part_id, generation),
                )
                db.execute(
                    "UPDATE work_units SET status=?,failure_code=NULL "
                    "WHERE run_id=? AND part_id=? AND status!=?",
                    (WorkStatus.EXCLUDED.value, run_id, part_id, WorkStatus.SUCCEEDED.value),
                )
                db.execute(
                    "INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,"
                    "entity_id,payload_json) VALUES(?,?,?,?,?,?,?)",
                    (
                        run_id,
                        generation,
                        stamp,
                        "part.excluded",
                        "part",
                        part_id,
                        json.dumps(evidence.document(), sort_keys=True),
                    ),
                )
            if pending:
                db.execute(
                    "UPDATE runs SET updated_at=? WHERE run_id=? AND generation=?",
                    (stamp, run_id, generation),
                )
            return True

    def exclusions(self, run_id: str) -> tuple[ExclusionView, ...]:
        with self._connect() as db:
            if not db.in_transaction:
                db.execute("BEGIN")
            self._generation(db, run_id)
            rows = db.execute(
                "SELECT p.part_id,p.generation,e.generation AS decided_generation,"
                "e.occurred_at,e.payload_json "
                "FROM parts p LEFT JOIN run_events e ON e.run_id=p.run_id "
                "AND e.entity_id=p.part_id "
                "AND e.kind=? AND e.sequence=(SELECT MAX(latest.sequence) FROM run_events latest "
                "WHERE latest.run_id=p.run_id AND latest.entity_id=p.part_id AND latest.kind=?) "
                "WHERE p.run_id=? AND p.status=? ORDER BY p.part_id",
                ("part.excluded", "part.excluded", run_id, WorkStatus.EXCLUDED.value),
            ).fetchall()
        result = []
        for row in rows:
            if row["payload_json"] is None:
                raise ConfigurationError(
                    f"Excluded part {row['part_id']!r} has no durable decision"
                )
            payload = json.loads(row["payload_json"])
            if not isinstance(payload, Mapping):
                raise ConfigurationError("exclusion decision must be a mapping")
            target = payload["target"]
            result.append(
                ExclusionView(
                    str(row["part_id"]),
                    int(row["generation"]),
                    int(row["decided_generation"]),
                    ExclusionReason(payload["reason"]),
                    AcceptedResultTarget(target["count"], tuple(target["part_ids"])),
                    tuple(AcceptedResultEvidence(**value) for value in payload["accepted"]),
                    str(row["occurred_at"]),
                )
            )
        return tuple(result)
