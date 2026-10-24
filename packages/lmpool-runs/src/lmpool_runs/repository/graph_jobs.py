
from __future__ import annotations

import json
import sqlite3
from decimal import Decimal

from lmpool.errors import ConfigurationError
from lmpool.serialization import canonical_hash, json_value

from lmpool_runs._shared import (
    GRAPH_POOL_KIND,
    GenerationMismatchError,
    RunIntegrityError,
    WorkerLeaseError,
    _now,
)
from lmpool_runs.graph_jobs import GraphNodeBinding, GraphNodeRunView
from lmpool_runs.repository.base import RepositoryBase
from lmpool_runs.stopping import AcceptedResultEvidence
from lmpool_runs.views import WorkStatus


def check_binding(
    db: sqlite3.Connection, binding: GraphNodeBinding, *, cancelling: bool = False
) -> None:
    parent = db.execute(
        "SELECT generation,status,pool_kind FROM runs WHERE run_id=?", (binding.parent_run_id,)
    ).fetchone()
    if parent is None or parent["generation"] != binding.generation:
        raise GenerationMismatchError("graph parent generation changed before child acceptance")
    if parent["pool_kind"] != GRAPH_POOL_KIND:
        raise RunIntegrityError("graph child parent must be a graph run")
    lease = db.execute(
        "SELECT worker_id FROM worker_leases WHERE run_id=?", (binding.parent_run_id,)
    ).fetchone()
    if lease is None or lease["worker_id"] != binding.lease_owner:
        raise WorkerLeaseError("graph parent lease changed before child acceptance")
    if parent["status"] not in ({"running", "cancel_requested"} if cancelling else {"running"}):
        raise RunIntegrityError("graph parent must be running before child acceptance")
    node = db.execute(
        "SELECT generation,status FROM parts WHERE run_id=? AND part_id=?",
        (binding.parent_run_id, binding.node_id),
    ).fetchone()
    if node is None or node["generation"] != binding.generation:
        raise RunIntegrityError("graph child references an unknown or stale parent node")
    required = {
        str(row[0])
        for row in db.execute(
            "SELECT needs_part_id FROM part_dependencies WHERE run_id=? AND part_id=?",
            (binding.parent_run_id, binding.node_id),
        ).fetchall()
    }
    if required != {value.part_id for value in binding.upstream}:
        raise RunIntegrityError("graph child must bind every declared upstream node")
    for evidence in binding.upstream:
        row = db.execute(
            "SELECT status,output_revision,output_text FROM parts WHERE run_id=? AND part_id=?",
            (binding.parent_run_id, evidence.part_id),
        ).fetchone()
        if (
            row is None
            or row["status"] != WorkStatus.SUCCEEDED.value
            or row["output_revision"] != evidence.output_revision
            or canonical_hash(row["output_text"]) != evidence.output_fingerprint
        ):
            raise RunIntegrityError("accepted graph input changed before child acceptance")


def record_binding(db: sqlite3.Connection, binding: GraphNodeBinding, child_run_id: str) -> None:
    db.execute(
        "INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,"
        "entity_id,payload_json) "
        "VALUES(?,?,?,?,?,?,?)",
        (
            binding.parent_run_id,
            binding.generation,
            _now(),
            "graph.node_run",
            "part",
            binding.node_id,
            json.dumps(
                {
                    "child_run_id": child_run_id,
                    "input_fingerprint": binding.input_fingerprint,
                    "upstream": json_value(binding.upstream),
                },
                sort_keys=True,
            ),
        ),
    )


def existing_child(db: sqlite3.Connection, binding: GraphNodeBinding) -> str | None:
    check_binding(db, binding)
    previous = db.execute(
        "SELECT generation,payload_json FROM run_events WHERE run_id=? AND entity_id=? AND kind=? "
        "ORDER BY sequence DESC LIMIT 1",
        (binding.parent_run_id, binding.node_id, "graph.node_run"),
    ).fetchone()
    if previous is None:
        return None
    payload = json.loads(previous["payload_json"])
    same = payload["input_fingerprint"] == binding.input_fingerprint
    if previous["generation"] == binding.generation:
        if not same:
            raise RunIntegrityError("graph node materialization changed within one generation")
        return str(payload["child_run_id"])
    policy = db.execute(
        "SELECT payload_json FROM run_events WHERE run_id=? AND generation=? AND kind=? "
        "ORDER BY sequence DESC LIMIT 1",
        (binding.parent_run_id, binding.generation, "graph.reset"),
    ).fetchone()
    if same and policy is not None and json.loads(policy[0])["preserve_checkpoints"]:
        child_run_id = str(payload["child_run_id"])
        record_binding(db, binding, child_run_id)
        return child_run_id
    return None


class GraphJobsAggregate(RepositoryBase):
    def graph_node_runs(self, run_id: str) -> tuple[GraphNodeRunView, ...]:
        with self._connect() as db:
            self._generation(db, run_id)
            rows = db.execute(
                "SELECT generation,entity_id,payload_json FROM run_events "
                "WHERE run_id=? AND kind=? "
                "ORDER BY sequence",
                (run_id, "graph.node_run"),
            ).fetchall()
        return tuple(
            GraphNodeRunView(
                run_id,
                str(row["entity_id"]),
                int(row["generation"]),
                payload["child_run_id"],
                payload["input_fingerprint"],
                tuple(AcceptedResultEvidence(**value) for value in payload["upstream"]),
            )
            for row in rows
            for payload in (json.loads(row["payload_json"]),)
        )

    def sync_graph_child_cost(self, binding: GraphNodeBinding, child_run_id: str) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            check_binding(db, binding, cancelling=True)
            association = db.execute(
                "SELECT payload_json FROM run_events WHERE run_id=? AND entity_id=? AND kind=? "
                "ORDER BY sequence DESC LIMIT 1",
                (binding.parent_run_id, binding.node_id, "graph.node_run"),
            ).fetchone()
            if association is None or json.loads(association[0])["child_run_id"] != child_run_id:
                raise RunIntegrityError("graph child association changed before cost sync")
            cost = db.execute("SELECT cost FROM runs WHERE run_id=?", (child_run_id,)).fetchone()
            if cost is None:
                raise ConfigurationError("graph cost references an unknown child")
            charged = db.execute(
                "SELECT payload_json FROM run_events WHERE run_id=? AND entity_id=? AND kind=? "
                "ORDER BY sequence DESC LIMIT 1",
                (binding.parent_run_id, child_run_id, "graph.child_cost"),
            ).fetchone()
            total = Decimal(str(cost[0]))
            previous = Decimal("0") if charged is None else Decimal(json.loads(charged[0])["cost"])
            delta = total - previous
            if delta < 0:
                raise RunIntegrityError("graph child cost decreased")
            if delta == 0:
                return
            for read_query, write_query, identity in (
                (
                    "SELECT cost FROM runs WHERE run_id=? AND run_id=?",
                    "UPDATE runs SET cost=? WHERE run_id=? AND run_id=?",
                    binding.parent_run_id,
                ),
                (
                    "SELECT cost FROM parts WHERE run_id=? AND part_id=?",
                    "UPDATE parts SET cost=? WHERE run_id=? AND part_id=?",
                    binding.node_id,
                ),
                (
                    "SELECT cost FROM work_units WHERE run_id=? AND unit_id=?",
                    "UPDATE work_units SET cost=? WHERE run_id=? AND unit_id=?",
                    binding.node_id,
                ),
            ):
                current = db.execute(
                    read_query,
                    (binding.parent_run_id, identity),
                ).fetchone()
                if current is None:
                    raise RunIntegrityError("graph cost target is missing")
                db.execute(
                    write_query,
                    (str(Decimal(str(current[0])) + delta), binding.parent_run_id, identity),
                )
            db.execute(
                "INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,"
                "entity_id,payload_json) "
                "VALUES(?,?,?,?,?,?,?)",
                (
                    binding.parent_run_id,
                    binding.generation,
                    _now(),
                    "graph.child_cost",
                    "run",
                    child_run_id,
                    json.dumps({"cost": str(total), "delta": str(delta)}),
                ),
            )
