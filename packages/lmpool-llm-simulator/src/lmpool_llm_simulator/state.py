
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lmpool.errors import BackendError, ConfigurationError
from lmpool.serialization import canonical_hash

from .faults import ScriptedFault


@dataclass(frozen=True, slots=True)
class StateStore:
    path: Path

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("BEGIN IMMEDIATE")
            application = connection.execute("PRAGMA application_id").fetchone()[0]
            if application not in {0, 1280136016}:
                raise ConfigurationError("state path belongs to another SQLite application")
            if application == 0:
                if connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchone():
                    raise ConfigurationError("scripted provider needs its own empty state database")
                connection.execute("PRAGMA application_id = 1280136016")
                connection.execute("PRAGMA user_version = 1")
            if connection.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise ConfigurationError("unsupported scripted provider state version")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS calls ("
                "scope TEXT, scenario TEXT, request TEXT, operation TEXT, ordinal INTEGER, "
                "PRIMARY KEY(scope,scenario,request,operation))"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                "id INTEGER PRIMARY KEY, scope TEXT, scenario TEXT, request TEXT, "
                "operation TEXT, ordinal INTEGER, case_name TEXT, model_name TEXT)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS batches ("
                "scope TEXT, submission_key TEXT, model TEXT, payload_hash TEXT, "
                "document TEXT, polls INTEGER, PRIMARY KEY(scope,submission_key))"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS intents (scope TEXT, submission_key TEXT, "
                "model TEXT, payload_hash TEXT, PRIMARY KEY(scope,submission_key))"
            )
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def record_call(
        self,
        scope: str,
        scenario: str,
        request: str,
        operation: str,
        case_name: str,
        model_name: str,
    ) -> int:
        with self._transaction() as connection:
            return self._record(
                connection, scope, scenario, request, operation, case_name, model_name
            )

    @staticmethod
    def _record(
        connection: sqlite3.Connection,
        scope: str,
        scenario: str,
        request: str,
        operation: str,
        case_name: str,
        model_name: str,
    ) -> int:
        connection.execute(
            "INSERT INTO calls VALUES (?,?,?,?,1) "
            "ON CONFLICT(scope,scenario,request,operation) DO UPDATE SET ordinal=ordinal+1",
            (scope, scenario, request, operation),
        )
        ordinal = int(
            connection.execute(
                "SELECT ordinal FROM calls "
                "WHERE scope=? AND scenario=? AND request=? AND operation=?",
                (scope, scenario, request, operation),
            ).fetchone()[0]
        )
        connection.execute(
            "INSERT INTO events(scope,scenario,request,operation,ordinal,case_name,model_name) "
            "VALUES (?,?,?,?,?,?,?)",
            (scope, scenario, request, operation, ordinal, case_name, model_name),
        )
        return ordinal

    def events(self, scope: str) -> tuple[Mapping[str, Any], ...]:
        with self._transaction() as connection:
            return tuple(
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM events WHERE scope=? ORDER BY id",
                    (scope,),
                )
            )

    def submit(
        self,
        scope: str,
        key: str,
        model: str,
        payload: object,
        document: Mapping[str, Any],
        faults: Mapping[str, Sequence[ScriptedFault]] | None = None,
    ) -> dict[str, Any]:
        fingerprint = canonical_hash(payload)
        document = json.loads(json.dumps(document))
        failure: BackendError | None = None
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM batches WHERE scope=? AND submission_key=?",
                (scope, key),
            ).fetchone()
            if row is not None:
                if row["model"] != model or row["payload_hash"] != fingerprint:
                    raise ConfigurationError("submission key already binds different batch inputs")
                return json.loads(row["document"])
            connection.execute(
                "INSERT INTO intents VALUES (?,?,?,?) ON CONFLICT(scope,submission_key) DO NOTHING",
                (scope, key, model, fingerprint),
            )
            intent = connection.execute(
                "SELECT model,payload_hash FROM intents WHERE scope=? AND submission_key=?",
                (scope, key),
            ).fetchone()
            if intent["model"] != model or intent["payload_hash"] != fingerprint:
                raise ConfigurationError("submission key already binds different batch inputs")
            for item in (*document["successes"], *document["errors"]):
                receipt = item["raw_metadata"]
                ordinal = self._record(
                    connection,
                    scope,
                    receipt["scenario_fingerprint"],
                    receipt["request_fingerprint"],
                    "batch",
                    receipt["case"],
                    item.get("model_name", "scripted-error"),
                )
                receipt["ordinal"] = ordinal
                script = (faults or {}).get(receipt["case"], ())
                if ordinal <= len(script):
                    failure = script[ordinal - 1].error()
                    break
            if failure is None:
                connection.execute(
                    "INSERT INTO batches VALUES (?,?,?,?,?,0)",
                    (scope, key, model, fingerprint, json.dumps(document)),
                )
        if failure is not None:
            raise failure
        return dict(document)

    def batch(
        self,
        scope: str,
        key: str,
        model: str,
        *,
        action: str = "read",
        pending_polls: int = 1,
    ) -> dict[str, Any] | None:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM batches WHERE scope=? AND submission_key=?",
                (scope, key),
            ).fetchone()
            if row is None:
                return None
            if row["model"] != model:
                raise ConfigurationError("batch reference does not match the captured model")
            document = json.loads(row["document"])
            ref = document["ref"]
            if ref["status"] not in {"completed", "cancelled", "failed"}:
                polls = row["polls"]
                if action == "cancel":
                    ref["status"] = ref["raw_status"] = "cancelled"
                elif action == "refresh":
                    polls += 1
                    ref["status"] = ref["raw_status"] = (
                        "completed" if polls > pending_polls else "running"
                    )
                connection.execute(
                    "UPDATE batches SET document=?,polls=? WHERE scope=? AND submission_key=?",
                    (json.dumps(document), polls, scope, key),
                )
            return document
