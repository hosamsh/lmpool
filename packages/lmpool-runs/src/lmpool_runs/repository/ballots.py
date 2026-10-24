
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any, cast

from lmpool.errors import ConfigurationError
from lmpool.serialization import json_value

from lmpool_runs._shared import _now
from lmpool_runs.ballots import BallotRecord
from lmpool_runs.errors import RunNotFoundError
from lmpool_runs.repository.base import RepositoryBase
from lmpool_runs.views import BallotView

_BALLOT_INSERT = (
    "INSERT OR REPLACE INTO ballots(run_id,ballot_id,part_id,generation,judge_id,"
    "match_id,candidate_a,candidate_b,presentation_order,origin_model,status,label,"
    "score,recusal_reason,payload_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
)


def _insert_ballots(
    db: sqlite3.Connection,
    run_id: str,
    generation: int,
    part_id: str,
    ballots: Sequence[BallotRecord],
) -> None:
    if not ballots:
        return
    now = _now()
    rows = []
    for record in ballots:
        if record.part_id != part_id:
            raise ConfigurationError(
                f"ballot {record.ballot_id!r} declares part {record.part_id!r} "
                f"but was recorded against part {part_id!r}"
            )
        rows.append(
            (
                run_id,
                record.ballot_id,
                part_id,
                generation,
                record.judge_id,
                record.match_id,
                record.candidate_a,
                record.candidate_b,
                record.presentation_order,
                record.origin_model,
                record.status,
                record.label,
                record.score,
                record.recusal_reason,
                json.dumps(json_value(record.payload), sort_keys=True),
                now,
            )
        )
    db.executemany(_BALLOT_INSERT, rows)


class BallotsAggregate(RepositoryBase):
    def ballots(self, run_id: str) -> tuple[BallotView, ...]:
        with self._connect() as db:
            if db.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone() is None:
                raise RunNotFoundError(run_id)
            rows = db.execute(
                "SELECT b.* FROM ballots b JOIN parts p ON p.run_id=b.run_id AND p.part_id=b.part_id "
                "WHERE b.run_id=? AND b.generation=p.generation "
                "ORDER BY b.part_id,b.ballot_id",
                (run_id,),
            ).fetchall()
        return tuple(
            BallotView(
                ballot_id=str(row["ballot_id"]),
                part_id=str(row["part_id"]),
                judge_id=str(row["judge_id"]),
                generation=int(row["generation"]),
                match_id=row["match_id"],
                candidate_a=row["candidate_a"],
                candidate_b=row["candidate_b"],
                presentation_order=str(row["presentation_order"]),
                origin_model=row["origin_model"],
                status=str(row["status"]),
                label=row["label"],
                score=row["score"],
                recusal_reason=row["recusal_reason"],
                payload=cast(Mapping[str, Any], json.loads(row["payload_json"])),
                created_at=str(row["created_at"]),
            )
            for row in rows
        )
