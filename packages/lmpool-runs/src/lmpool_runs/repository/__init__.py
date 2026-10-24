
from __future__ import annotations

from lmpool_runs.evidence import EvidenceSnapshot, build_evidence_snapshot
from lmpool_runs.repository.attempts import AttemptsAggregate
from lmpool_runs.repository.ballots import BallotsAggregate
from lmpool_runs.repository.base import RepositoryBase
from lmpool_runs.repository.batch_snapshots import BatchSnapshotsAggregate
from lmpool_runs.repository.exclusions import ExclusionsAggregate
from lmpool_runs.repository.forecast import ForecastAggregate
from lmpool_runs.repository.graph_jobs import GraphJobsAggregate
from lmpool_runs.repository.leases import LeasesAggregate
from lmpool_runs.repository.parts import PartsAggregate
from lmpool_runs.repository.runs import RunsAggregate
from lmpool_runs.repository.schema import SchemaMixin
from lmpool_runs.repository.work_units import WorkUnitsAggregate


class RunRepository(
    SchemaMixin,
    ForecastAggregate,
    BatchSnapshotsAggregate,
    RunsAggregate,
    PartsAggregate,
    BallotsAggregate,
    ExclusionsAggregate,
    GraphJobsAggregate,
    WorkUnitsAggregate,
    AttemptsAggregate,
    LeasesAggregate,
    RepositoryBase,
):
    def evidence_snapshot(self, run_id: str) -> EvidenceSnapshot:
        with self._connect() as db:
            db.execute("BEGIN")
            return build_evidence_snapshot(
                self.run(run_id),
                self.envelope(run_id),
                self.parts(run_id),
                self.work_units(run_id),
                self.ballots(run_id),
                self.exclusions(run_id),
                self.graph_node_runs(run_id),
            )


__all__ = ["RunRepository"]
