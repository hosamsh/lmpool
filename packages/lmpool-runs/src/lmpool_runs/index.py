
from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from lmpool_runs._shared import _now
from lmpool_runs.runtime import SQLiteConfig


class RunLocationRepository:
    def __init__(self, path: str | Path, *, sqlite_config: SQLiteConfig | None = None) -> None:
        sqlite_config = SQLiteConfig() if sqlite_config is None else sqlite_config
        if not isinstance(sqlite_config, SQLiteConfig):
            raise TypeError("sqlite_config must be a SQLiteConfig")
        self.sqlite_config = sqlite_config
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS run_locations ("
                "run_id TEXT PRIMARY KEY, state_path TEXT NOT NULL, created_at TEXT NOT NULL)"
            )

    def register(self, run_id: str, state_path: str | Path) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT INTO run_locations(run_id,state_path,created_at) VALUES(?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET state_path=excluded.state_path",
                (run_id, str(Path(state_path).resolve()), _now()),
            )

    def resolve(self, run_id: str) -> Path:
        with self._connect() as db:
            row = db.execute(
                "SELECT state_path FROM run_locations WHERE run_id=?", (run_id,)
            ).fetchone()
        if row is None:
            raise KeyError(
                f"Unknown run location: {run_id}; pass --state or select the submitting "
                "run index with --index/LMPOOL_RUN_INDEX"
            )
        return Path(row[0])

    def state_paths(self) -> tuple[Path, ...]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT DISTINCT state_path FROM run_locations ORDER BY state_path"
            ).fetchall()
        return tuple(Path(row[0]) for row in rows)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(
            sqlite3.connect(self.path, timeout=self.sqlite_config.busy_timeout_seconds)
        ) as db:
            with db:
                yield db


@dataclass(frozen=True, slots=True)
class RunIndexConfig:
    path: Path

    @classmethod
    def from_environment(
        cls, env: Mapping[str, str] | None = None, *, cwd: Path | None = None
    ) -> RunIndexConfig:
        values = os.environ if env is None else env
        base = Path.cwd() if cwd is None else cwd
        explicit = values.get("LMPOOL_RUN_INDEX")
        if explicit:
            return cls((base / Path(explicit).expanduser()).resolve())
        state_home = values.get("XDG_STATE_HOME")
        root = Path(state_home).expanduser() if state_home else Path.home() / ".local" / "state"
        return cls((base / root / "lmpool" / "run-index.db").resolve())
