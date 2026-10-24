
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from lmpool.errors import BatchSnapshotError, ConfigurationError
from lmpool_batch.models import BatchJobSnapshot

from lmpool_runs.runtime import SQLiteConfig
from lmpool_runs.schema import RUN_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class SQLiteBatchReferenceStore:
    state_paths: tuple[Path, ...] = ()
    index_path: Path | None = None
    sqlite_config: SQLiteConfig = field(default_factory=SQLiteConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "state_paths", tuple(Path(p) for p in self.state_paths))
        if not self.state_paths and self.index_path is None:
            raise ConfigurationError("orphan scan requires --state PATH or --index PATH")

    @contextmanager
    def _connect(self, path: Path) -> Iterator[sqlite3.Connection]:
        try:
            source = path.expanduser().resolve(strict=True)
            if not source.is_file():
                raise ConfigurationError(f"batch reference source is not a file: {source}")
            with closing(
                sqlite3.connect(
                    source.as_uri() + "?mode=ro",
                    uri=True,
                    timeout=self.sqlite_config.busy_timeout_seconds,
                )
            ) as db:
                db.execute("BEGIN")
                yield db
        except (OSError, sqlite3.Error) as exc:
            raise ConfigurationError(f"could not read batch reference source {path}") from exc

    def selected_state_paths(self) -> tuple[Path, ...]:
        paths = list(self.state_paths)
        if self.index_path is not None:
            with self._connect(self.index_path) as db:
                paths.extend(
                    Path(row[0])
                    for row in db.execute("SELECT DISTINCT state_path FROM run_locations")
                )
        return tuple(sorted({path.expanduser().resolve() for path in paths}))

    def provider_batch_ids(self, provider: str) -> frozenset[str]:
        references: set[str] = set()
        for path in self.selected_state_paths():
            with self._connect(path) as db:
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version != RUN_SCHEMA_VERSION:
                    raise ConfigurationError(
                        f"state database {path} has unsupported schema version {version}; "
                        f"batch inspection requires version {RUN_SCHEMA_VERSION}"
                    )
                for run_id, part_id, generation, payload in db.execute(
                    "SELECT run_id,part_id,generation,snapshot_json FROM provider_batch_jobs"
                ):
                    try:
                        snapshot = BatchJobSnapshot.from_json(payload)
                    except (BatchSnapshotError, KeyError, TypeError, ValueError) as exc:
                        raise ConfigurationError(
                            f"invalid batch snapshot in {path}, run {run_id}, "
                            f"part {part_id}, generation {generation}"
                        ) from exc
                    references.update(
                        ref.external_batch_id
                        for ref in snapshot.provider_batches
                        if ref.provider == provider
                    )
        return frozenset(references)
