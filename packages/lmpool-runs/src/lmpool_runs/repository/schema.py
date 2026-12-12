from __future__ import annotations

import sqlite3

from lmpool.errors import ConfigurationError

from lmpool_runs.repository.base import RepositoryBase
from lmpool_runs.schema import _RUN_SCHEMA_COLUMNS, RUN_SCHEMA_VERSION


class SchemaMixin(RepositoryBase):
    def _initialize(self) -> None:
        with self._connect() as db:
            version = int(db.execute("PRAGMA user_version").fetchone()[0])
            existing_tables = db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            if version == 0 and existing_tables:
                if self._schema_matches_current(db):
                    db.execute("BEGIN IMMEDIATE")
                    db.execute(f"PRAGMA user_version = {RUN_SCHEMA_VERSION}")
                    return
                names = ", ".join(str(row[0]) for row in existing_tables)
                raise ConfigurationError(
                    f"State database {self.path} predates durable schema version "
                    f"{RUN_SCHEMA_VERSION} (found schema-incompatible unversioned tables: {names}). "
                    "Forward-only schema changes are not migrated; use a new state path."
                )
            if version not in {0, RUN_SCHEMA_VERSION}:
                raise ConfigurationError(
                    f"State database {self.path} has unsupported schema version {version}; "
                    f"this lmpool build requires version {RUN_SCHEMA_VERSION}."
                )
            if version == RUN_SCHEMA_VERSION:
                return
            db.execute("PRAGMA journal_mode = WAL").fetchone()
            db.executescript(
                f"""
                BEGIN IMMEDIATE;
                CREATE TABLE worker_policy (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    policy_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
                    pool_kind TEXT NOT NULL, status TEXT NOT NULL, spec_json TEXT NOT NULL,
                    spec_path TEXT,
                    resolved_json TEXT NOT NULL,
                    active_pool_path TEXT,
                    fingerprint TEXT NOT NULL, generation INTEGER NOT NULL DEFAULT 0,
                    cost TEXT NOT NULL DEFAULT '0', created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                    , estimated_cost_cold TEXT NOT NULL DEFAULT '0'
                    , estimated_cost_warm TEXT NOT NULL DEFAULT '0'
                    , estimated_cost_expected TEXT
                    , forecast_sample_count INTEGER NOT NULL DEFAULT 0
                    , forecast_confidence TEXT NOT NULL DEFAULT 'none'
                    , next_poll_at TEXT
                );
                CREATE TABLE IF NOT EXISTS parts (
                    run_id TEXT NOT NULL, part_id TEXT NOT NULL, status TEXT NOT NULL,
                    generation INTEGER NOT NULL, input_text TEXT NOT NULL, output_text TEXT,
                    failure_code TEXT, cost TEXT NOT NULL DEFAULT '0',
                    output_revision INTEGER NOT NULL DEFAULT 0,
                    logical_weight INTEGER NOT NULL,
                    logical_item_ids_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, part_id), FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                    part_id TEXT NOT NULL, unit_id TEXT NOT NULL,
                    generation INTEGER NOT NULL, revision INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    model_name TEXT, provider TEXT, cost TEXT NOT NULL DEFAULT '0',
                    failure_code TEXT, failure_message TEXT, retryable INTEGER,
                    failure_stage TEXT,
                    failure_status_code INTEGER,
                    failure_provider_code TEXT,
                    failure_retry_after_seconds REAL,
                    reconciled TEXT, started_at TEXT NOT NULL, finished_at TEXT,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
                    cache_write_input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    requested_output_tokens INTEGER,
                    finish_reason TEXT,
                    reasoning_tokens INTEGER,
                    external_attempt_key TEXT,
                    output_text TEXT,
                    FOREIGN KEY (run_id, part_id) REFERENCES parts(run_id, part_id)
                );
                CREATE TABLE IF NOT EXISTS work_units (
                    run_id TEXT NOT NULL, unit_id TEXT NOT NULL, part_id TEXT NOT NULL,
                    kind TEXT NOT NULL, status TEXT NOT NULL, generation INTEGER NOT NULL,
                    input_text TEXT NOT NULL, output_text TEXT, failure_code TEXT,
                    model_name TEXT, provider TEXT, cost TEXT NOT NULL DEFAULT '0',
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
                    cache_write_input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_cold TEXT NOT NULL DEFAULT '0',
                    estimated_cost_warm TEXT NOT NULL DEFAULT '0',
                    plan_generation INTEGER,
                    PRIMARY KEY (run_id, unit_id),
                    FOREIGN KEY (run_id, part_id) REFERENCES parts(run_id, part_id)
                );
                CREATE TABLE IF NOT EXISTS work_dependencies (
                    run_id TEXT NOT NULL, unit_id TEXT NOT NULL, needs_unit_id TEXT NOT NULL,
                    PRIMARY KEY (run_id, unit_id, needs_unit_id),
                    FOREIGN KEY (run_id, unit_id) REFERENCES work_units(run_id, unit_id),
                    FOREIGN KEY (run_id, needs_unit_id) REFERENCES work_units(run_id, unit_id)
                );
                CREATE TABLE IF NOT EXISTS part_dependencies (
                    run_id TEXT NOT NULL, part_id TEXT NOT NULL,
                    needs_part_id TEXT NOT NULL,
                    PRIMARY KEY (run_id, part_id, needs_part_id),
                    FOREIGN KEY (run_id, part_id) REFERENCES parts(run_id, part_id),
                    FOREIGN KEY (run_id, needs_part_id) REFERENCES parts(run_id, part_id)
                );
                CREATE TABLE IF NOT EXISTS worker_leases (
                    run_id TEXT PRIMARY KEY, worker_id TEXT NOT NULL,
                    acquired_at TEXT NOT NULL, heartbeat_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );
                CREATE TABLE IF NOT EXISTS config_revisions (
                    run_id TEXT NOT NULL, revision INTEGER NOT NULL,
                    semantic_fingerprint TEXT NOT NULL, pool_fingerprint TEXT NOT NULL,
                    pool_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, revision),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );
                CREATE TABLE IF NOT EXISTS provider_batch_jobs (
                    run_id TEXT NOT NULL, part_id TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    snapshot_json TEXT NOT NULL, updated_at TEXT NOT NULL,
                    transient_poll_failures INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (run_id, part_id, generation),
                    FOREIGN KEY (run_id, part_id) REFERENCES parts(run_id, part_id)
                );
                CREATE TABLE IF NOT EXISTS run_failures (
                    failure_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL, part_id TEXT, code TEXT NOT NULL,
                    stage TEXT NOT NULL, retryable INTEGER NOT NULL,
                    message TEXT NOT NULL, created_at TEXT NOT NULL,
                    status_code INTEGER, provider_code TEXT, retry_after_seconds REAL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );
                CREATE TABLE IF NOT EXISTS forecast_observations (
                    observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    deployment TEXT NOT NULL,
                    prefix_fingerprint TEXT NOT NULL,
                    cost TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    cached_input_tokens INTEGER NOT NULL,
                    cache_write_input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                    , external_attempt_key TEXT
                );
                CREATE TABLE IF NOT EXISTS run_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    occurred_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT,
                    payload_json TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );
                CREATE INDEX IF NOT EXISTS run_event_sequence
                    ON run_events(run_id,sequence);
                CREATE INDEX IF NOT EXISTS forecast_observation_key
                    ON forecast_observations(deployment,prefix_fingerprint);
                CREATE UNIQUE INDEX IF NOT EXISTS batch_attempt_key
                    ON attempts(run_id,generation,external_attempt_key)
                    WHERE external_attempt_key IS NOT NULL;
                CREATE UNIQUE INDEX IF NOT EXISTS forecast_external_attempt_key
                    ON forecast_observations(external_attempt_key)
                    WHERE external_attempt_key IS NOT NULL;
                CREATE TABLE IF NOT EXISTS ballots (
                    run_id TEXT NOT NULL, ballot_id TEXT NOT NULL, part_id TEXT NOT NULL,
                    generation INTEGER NOT NULL, judge_id TEXT NOT NULL, match_id TEXT,
                    candidate_a TEXT, candidate_b TEXT, presentation_order TEXT NOT NULL,
                    origin_model TEXT, status TEXT NOT NULL, label TEXT, score TEXT,
                    recusal_reason TEXT, payload_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, ballot_id, generation),
                    FOREIGN KEY (run_id, part_id) REFERENCES parts(run_id, part_id)
                );
                CREATE INDEX IF NOT EXISTS ballot_part
                    ON ballots(run_id,part_id,generation);
                CREATE TRIGGER run_event_created AFTER INSERT ON runs BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,NEW.generation,NEW.created_at,'run.created','run',NEW.run_id,
                        json_object('status',NEW.status,'cost',NEW.cost));
                END;
                CREATE TRIGGER run_event_updated AFTER UPDATE ON runs BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,NEW.generation,NEW.updated_at,'run.updated','run',NEW.run_id,
                        json_object('status',NEW.status,'cost',NEW.cost));
                END;
                CREATE TRIGGER part_event_created AFTER INSERT ON parts BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,NEW.generation,strftime('%Y-%m-%dT%H:%M:%fZ','now'),'part.created','part',NEW.part_id,
                        json_object('status',NEW.status,'cost',NEW.cost,'logical_weight',NEW.logical_weight));
                END;
                CREATE TRIGGER part_event_updated AFTER UPDATE ON parts BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,NEW.generation,strftime('%Y-%m-%dT%H:%M:%fZ','now'),'part.updated','part',NEW.part_id,
                        json_object('status',NEW.status,'cost',NEW.cost,'output_revision',NEW.output_revision));
                END;
                CREATE TRIGGER unit_event_created AFTER INSERT ON work_units BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,NEW.generation,strftime('%Y-%m-%dT%H:%M:%fZ','now'),'work_unit.created','work_unit',NEW.unit_id,
                        json_object('status',NEW.status,'part_id',NEW.part_id,'kind',NEW.kind));
                END;
                CREATE TRIGGER unit_event_updated AFTER UPDATE ON work_units BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,NEW.generation,strftime('%Y-%m-%dT%H:%M:%fZ','now'),'work_unit.updated','work_unit',NEW.unit_id,
                        json_object('status',NEW.status,'part_id',NEW.part_id,'model_name',NEW.model_name,'provider',NEW.provider,'cost',NEW.cost));
                END;
                CREATE TRIGGER attempt_event_created AFTER INSERT ON attempts BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,NEW.generation,NEW.started_at,'attempt.started','attempt',CAST(NEW.attempt_id AS TEXT),
                        json_object('status',NEW.status,'part_id',NEW.part_id,'unit_id',NEW.unit_id,'model_name',NEW.model_name,'provider',NEW.provider));
                END;
                CREATE TRIGGER attempt_event_updated AFTER UPDATE ON attempts BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,NEW.generation,COALESCE(NEW.finished_at,NEW.started_at),'attempt.updated','attempt',CAST(NEW.attempt_id AS TEXT),
                        json_object('status',NEW.status,'part_id',NEW.part_id,'unit_id',NEW.unit_id,'model_name',NEW.model_name,'provider',NEW.provider,'cost',NEW.cost));
                END;
                CREATE TRIGGER failure_event_created AFTER INSERT ON run_failures BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,(SELECT generation FROM runs WHERE run_id=NEW.run_id),NEW.created_at,'failure.recorded','failure',CAST(NEW.failure_id AS TEXT),
                        json_object('part_id',NEW.part_id,'code',NEW.code,'stage',NEW.stage,'retryable',NEW.retryable));
                END;
                CREATE TRIGGER revision_event_created AFTER INSERT ON config_revisions BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,(SELECT generation FROM runs WHERE run_id=NEW.run_id),NEW.created_at,'revision.created','revision',CAST(NEW.revision AS TEXT),
                        json_object('revision',NEW.revision,'semantic_fingerprint',NEW.semantic_fingerprint,'pool_fingerprint',NEW.pool_fingerprint));
                END;
                CREATE TRIGGER batch_event_created AFTER INSERT ON provider_batch_jobs BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,NEW.generation,NEW.updated_at,'provider_batch.created','provider_batch',NEW.part_id,
                        json_object('part_id',NEW.part_id));
                END;
                CREATE TRIGGER batch_event_updated AFTER UPDATE ON provider_batch_jobs BEGIN
                    INSERT INTO run_events(run_id,generation,occurred_at,kind,entity_type,entity_id,payload_json)
                    VALUES(NEW.run_id,NEW.generation,NEW.updated_at,'provider_batch.updated','provider_batch',NEW.part_id,
                        json_object('part_id',NEW.part_id));
                END;
                PRAGMA user_version = {RUN_SCHEMA_VERSION};
                COMMIT;
                """
            )

    @staticmethod
    def _schema_matches_current(db: sqlite3.Connection) -> bool:
        tables = {
            str(row[0])
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        if tables != set(_RUN_SCHEMA_COLUMNS):
            return False
        for table, expected in _RUN_SCHEMA_COLUMNS.items():
            if table not in _RUN_SCHEMA_COLUMNS:
                raise RuntimeError(f"Refusing to inspect unknown schema table {table!r}")
            columns = {
                str(row[1]) for row in db.execute(f'PRAGMA table_info("{table}")').fetchall()
            }
            if columns != expected:
                return False
        indexes = {
            str(row[0])
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        return {
            "forecast_observation_key",
            "batch_attempt_key",
            "forecast_external_attempt_key",
            "run_event_sequence",
            "ballot_part",
        }.issubset(indexes)
