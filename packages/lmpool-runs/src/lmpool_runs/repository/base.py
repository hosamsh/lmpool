
from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from lmpool_runs._shared import GenerationMismatchError, WorkerLeaseError
from lmpool_runs.errors import RunNotFoundError
from lmpool_runs.repository._session import _RepositorySession
from lmpool_runs.runtime import RuntimeConfig


@dataclass(frozen=True)
class _WorkerFence:
    run_id: str
    worker_id: str
    generation: int


class RepositoryBase:
    def __init__(self, path: str | Path, *, runtime_config: RuntimeConfig | None = None) -> None:
        self.runtime_config = RuntimeConfig() if runtime_config is None else runtime_config
        self.runtime_config.require_supported()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._worker_fence: ContextVar[_WorkerFence | None] = ContextVar(
            "run_worker_fence", default=None
        )
        self._connection = sqlite3.connect(
            self.path,
            timeout=self.runtime_config.sqlite.busy_timeout_seconds,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        try:
            self._initialize()
        except BaseException:
            self._connection.close()
            raise

    def _initialize(self) -> None:
        raise NotImplementedError("RunRepository assembly is missing SchemaMixin")

    def _connect(self) -> _RepositorySession:
        return _RepositorySession(self._connection, self._lock)

    @contextmanager
    def worker_scope(self, run_id: str, worker_id: str, generation: int) -> Iterator[None]:
        token = self._worker_fence.set(_WorkerFence(run_id, worker_id, generation))
        try:
            yield
        finally:
            self._worker_fence.reset(token)

    def _generation(
        self,
        db: sqlite3.Connection,
        run_id: str,
        expected_generation: int | None = None,
    ) -> int:
        fence = self._worker_fence.get()
        if fence is not None and fence.run_id == run_id:
            if not db.in_transaction:
                db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT r.generation,l.worker_id FROM runs r "
                "LEFT JOIN worker_leases l ON l.run_id=r.run_id WHERE r.run_id=?",
                (run_id,),
            ).fetchone()
            if row is None or row[1] != fence.worker_id:
                raise WorkerLeaseError(f"Worker {fence.worker_id} no longer owns run {run_id}")
            if expected_generation is None:
                expected_generation = fence.generation
        else:
            row = db.execute("SELECT generation FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        current = int(row[0])
        if expected_generation is not None and current != expected_generation:
            raise GenerationMismatchError(
                f"Run {run_id} advanced from generation {expected_generation} to {current}"
            )
        return current

    def close(self) -> None:
        with self._lock:
            self._connection.close()
