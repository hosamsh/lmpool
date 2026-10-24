
from __future__ import annotations

import json
from datetime import UTC, datetime

from lmpool.errors import ConfigurationError

from lmpool_runs._shared import WorkerLeaseError, _now
from lmpool_runs.repository.base import RepositoryBase


class LeasesAggregate(RepositoryBase):
    def claim(self, run_id: str, worker_id: str) -> bool:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            policy = json.dumps(
                self.runtime_config.lease_document(), sort_keys=True, separators=(",", ":")
            )
            db.execute(
                "INSERT INTO worker_policy(singleton,policy_json) VALUES(1,?) "
                "ON CONFLICT(singleton) DO NOTHING",
                (policy,),
            )
            configured = db.execute(
                "SELECT policy_json FROM worker_policy WHERE singleton=1"
            ).fetchone()
            if configured[0] != policy:
                raise ConfigurationError(
                    "Worker lease policy differs from the recorded policy for this state "
                    "database; all claimants must use the same policy. Select a new state path "
                    "for a different policy."
                )
            row = db.execute(
                "SELECT worker_id,heartbeat_at FROM worker_leases WHERE run_id=?", (run_id,)
            ).fetchone()
            now = datetime.now(UTC)
            if row is not None:
                heartbeat = datetime.fromisoformat(row["heartbeat_at"])
                if (
                    now - heartbeat
                ).total_seconds() <= self.runtime_config.worker.lease.stale_after_seconds:
                    return row["worker_id"] == worker_id
                db.execute("DELETE FROM worker_leases WHERE run_id=?", (run_id,))
            stamp = now.isoformat()
            db.execute(
                "INSERT INTO worker_leases(run_id,worker_id,acquired_at,heartbeat_at) VALUES(?,?,?,?)",
                (run_id, worker_id, stamp, stamp),
            )
            return True

    def heartbeat(self, run_id: str, worker_id: str) -> None:
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE worker_leases SET heartbeat_at=? WHERE run_id=? AND worker_id=?",
                (_now(), run_id, worker_id),
            )
            if cursor.rowcount != 1:
                raise WorkerLeaseError(f"Worker {worker_id} no longer owns run {run_id}")

    def assert_lease(self, run_id: str, worker_id: str) -> None:
        with self._connect() as db:
            row = db.execute(
                "SELECT worker_id FROM worker_leases WHERE run_id=?", (run_id,)
            ).fetchone()
        if row is None or row["worker_id"] != worker_id:
            raise WorkerLeaseError(f"Worker {worker_id} no longer owns run {run_id}")

    def release(self, run_id: str, worker_id: str) -> None:
        with self._connect() as db:
            db.execute(
                "DELETE FROM worker_leases WHERE run_id=? AND worker_id=?", (run_id, worker_id)
            )
