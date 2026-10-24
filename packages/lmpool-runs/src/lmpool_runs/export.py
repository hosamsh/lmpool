
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from lmpool.errors import ConfigurationError
from lmpool.serialization import json_value

from lmpool_runs._shared import _offload
from lmpool_runs.compilers import CompilerRegistry, default_compiler_registry
from lmpool_runs.repository import RunRepository
from lmpool_runs.runtime import RuntimeConfig
from lmpool_runs.views import ProgressView, _percent

DEFAULT_EXPORT_PAGE_SIZE = 1000
DEFAULT_EXPORT_EVENTS_LIMIT = 2000


@dataclass(frozen=True, slots=True)
class ExportRequest:
    state_paths: tuple[Path, ...]
    run_ids: frozenset[str] = frozenset()
    events_limit: int | None = None
    page_size: int | None = None

    def __post_init__(self) -> None:
        if not self.state_paths:
            raise ConfigurationError("export requires at least one state path")
        if self.events_limit is not None and (
            type(self.events_limit) is not int or not 1 <= self.events_limit <= 5000
        ):
            raise ConfigurationError("events_limit must be between 1 and 5000")
        if self.page_size is not None and (
            type(self.page_size) is not int or not 1 <= self.page_size <= 1000
        ):
            raise ConfigurationError("page_size must be between 1 and 1000")


class RunExportService:
    def __init__(
        self,
        *,
        compilers: CompilerRegistry | None = None,
        runtime_config: RuntimeConfig | None = None,
    ) -> None:
        self._compilers = compilers
        self.runtime_config = RuntimeConfig() if runtime_config is None else runtime_config
        self.runtime_config.require_supported()

    async def export(self, request: ExportRequest) -> Mapping[str, Any]:
        return await _offload(self._export, request)

    def _export(self, request: ExportRequest) -> Mapping[str, Any]:
        request = replace(
            request,
            events_limit=self.runtime_config.export.events_limit
            if request.events_limit is None
            else request.events_limit,
            page_size=self.runtime_config.export.page_size
            if request.page_size is None
            else request.page_size,
        )
        wanted = request.run_ids
        found: set[str] = set()
        runs: list[Mapping[str, Any]] = []
        for state_path in request.state_paths:
            repository = RunRepository(state_path, runtime_config=self.runtime_config)
            try:
                runs.extend(
                    self._export_state(
                        repository,
                        state_path,
                        wanted=wanted,
                        found=found,
                        events_limit=cast(int, request.events_limit),
                        page_size=cast(int, request.page_size),
                    )
                )
            finally:
                repository.close()
        missing = wanted - found
        if missing:
            raise ConfigurationError(f"unknown run id(s): {', '.join(sorted(missing))}")
        return {
            "exported_at": datetime.now(tz=UTC).isoformat(),
            "runs": runs,
        }

    def _export_state(
        self,
        repository: RunRepository,
        state_path: Path,
        *,
        wanted: frozenset[str],
        found: set[str],
        events_limit: int,
        page_size: int,
    ) -> list[Mapping[str, Any]]:
        compilers = self._compilers or default_compiler_registry()
        exported: list[Mapping[str, Any]] = []
        offset = 0
        while True:
            listing = repository.list_runs(limit=page_size, offset=offset)
            for summary in listing.runs:
                if wanted and summary.run_id not in wanted:
                    continue
                found.add(summary.run_id)
                counts = repository.progress_counts(summary.run_id)
                (
                    kind,
                    part_counts,
                    unit_counts,
                    attempt_counts,
                    total_weight,
                    terminal_weight,
                    succeeded_weight,
                ) = counts
                progress = compilers.project_progress(
                    kind,
                    ProgressView(
                        summary.run_id,
                        part_counts,
                        unit_counts,
                        attempt_counts,
                        total_weight,
                        terminal_weight,
                        succeeded_weight,
                        _percent(terminal_weight, total_weight),
                        _percent(succeeded_weight, total_weight),
                    ),
                )
                exported.append(
                    {
                        "state_path": str(state_path),
                        "status": repository.run(summary.run_id),
                        "progress": progress,
                        "parts": repository.parts(summary.run_id),
                        "work_units": repository.work_units(summary.run_id),
                        "attempts": repository.attempt_details(summary.run_id),
                        "failures": repository.failures(summary.run_id),
                        "revisions": repository.revisions(summary.run_id),
                        "events": repository.events(summary.run_id, limit=events_limit),
                    }
                )
            offset += len(listing.runs)
            if offset >= listing.total or not listing.runs:
                break
        return exported


async def export_run_documents(
    state_paths: tuple[Path, ...],
    *,
    run_ids: frozenset[str] = frozenset(),
    events_limit: int | None = None,
    page_size: int | None = None,
    compilers: CompilerRegistry | None = None,
    runtime_config: RuntimeConfig | None = None,
) -> Mapping[str, Any]:
    service = RunExportService(compilers=compilers, runtime_config=runtime_config)
    document = await service.export(
        ExportRequest(
            state_paths=state_paths,
            run_ids=run_ids,
            events_limit=events_limit,
            page_size=page_size,
        )
    )
    return cast(Mapping[str, Any], json_value(document))


__all__ = [
    "DEFAULT_EXPORT_EVENTS_LIMIT",
    "DEFAULT_EXPORT_PAGE_SIZE",
    "ExportRequest",
    "RunExportService",
    "export_run_documents",
]
