
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lmpool.config import PoolKind
from lmpool.documents import DocumentLimits
from lmpool.pool import OnlinePool
from lmpool.providers import ProviderRegistry
from lmpool.runtime import PoolRuntime
from lmpool_batch.pool import BatchPool

from lmpool_runs._shared import GRAPH_POOL_KIND
from lmpool_runs.configuration import ApplicationConfig
from lmpool_runs.limits import (
    SourceLimits,
)
from lmpool_runs.runtime import RuntimeConfig
from lmpool_runs.service.base import RunServiceBase
from lmpool_runs.service.batch import BatchExecutionAdapter
from lmpool_runs.service.graph import GraphExecutionAdapter
from lmpool_runs.service.graph_jobs import GraphJobExecutor
from lmpool_runs.service.online import OnlineExecutionAdapter

if TYPE_CHECKING:
    from lmpool_runs.compilers import CompilerRegistry
    from lmpool_runs.index import RunLocationRepository
    from lmpool_runs.repository import RunRepository


class RunService(RunServiceBase):
    def __init__(
        self,
        repository: RunRepository,
        *,
        compilers: CompilerRegistry | None = None,
        backends: Mapping[str, Any] | None = None,
        pools: Mapping[Path, OnlinePool | BatchPool] | None = None,
        locations: RunLocationRepository | None = None,
        owns_repository: bool = False,
        runtime: PoolRuntime | None = None,
        source_limits: SourceLimits | None = None,
        document_limits: DocumentLimits | None = None,
        runtime_config: RuntimeConfig | None = None,
        application_config: ApplicationConfig | None = None,
        env: Mapping[str, str] | None = None,
        provider_registry: ProviderRegistry | None = None,
    ) -> None:
        super().__init__(
            repository,
            compilers=compilers,
            backends=backends,
            pools=pools,
            locations=locations,
            owns_repository=owns_repository,
            runtime=runtime,
            source_limits=source_limits,
            document_limits=document_limits,
            runtime_config=runtime_config,
            application_config=application_config,
            env=env,
            provider_registry=provider_registry,
        )
        self.batch_adapter = BatchExecutionAdapter(
            store=self._run_store,
            pool_for=self._pool_for,
            restored_run=self._restored_run,
        )
        self.graph_adapter = GraphExecutionAdapter(
            store=self._run_store,
            coordinator=self._dependency_coordinator,
            context_of=self._execution_context,
            finalize=self._finalize_run,
            settle_failure=self._settle_part_failure,
            batch=self.batch_adapter,
            pool_for_node=self._pool_for_graph_node,
            restored_run=self._restored_run,
            compilers=self.compilers,
            graph_jobs=GraphJobExecutor(
                store=self._run_store,
                compilers=self.compilers,
                advance=self.advance,
                rerun_failed=self._rerun_graph_child_failed,
                result=self.result,
                request_cancel=self.request_cancel,
            ),
        )
        self.online_adapter = OnlineExecutionAdapter(
            store=self._run_store,
            coordinator=self._dependency_coordinator,
            context_of=self._execution_context,
            finalize=self._finalize_run,
            settle_failure=self._settle_part_failure,
            batch=self.batch_adapter,
            pool_for=self._pool_for,
            restored_run=self._restored_run,
        )
        self._engines.update(
            {
                PoolKind.ONLINE.value: self.online_adapter,
                PoolKind.BATCH.value: self.online_adapter,
                GRAPH_POOL_KIND: self.graph_adapter,
            }
        )

    async def _rerun_graph_child_failed(self, run_id: str) -> None:
        from lmpool_runs.views import RerunSelection

        await self.rerun(run_id, selection=RerunSelection.FAILED)


__all__ = ["RunService"]
