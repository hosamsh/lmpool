
from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
import uuid
from collections.abc import (
    AsyncIterator,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast

from lmpool.config import (
    PoolConfig,
    dump_pool_config,
    load_pool_config,
    parse_pool_config,
)
from lmpool.connections import effective_secret_env
from lmpool.documents import DocumentLimits
from lmpool.errors import ConfigurationError, ModelFitError
from lmpool.pool import OnlinePool
from lmpool.providers import ProviderRegistry, discovered_providers
from lmpool.runtime import PoolRuntime
from lmpool.serialization import canonical_hash, json_value
from lmpool.validation import require_finite_number
from lmpool_batch.pool import BatchPool

from lmpool_runs._composition import build_runtime_pool, validate_pool_options
from lmpool_runs._semantics import _compiled_semantics, _fingerprint, _jsonable, _semantic_payload
from lmpool_runs._shared import (
    COOLING_RETRY_FLOOR_SECONDS,
    GRAPH_POOL_KIND,
    SETTLEMENT_RETRY_SECONDS,
    GenerationMismatchError,
    RunIntegrityError,
    WorkerLeaseError,
    _failure_detail,
    _failure_stage,
    _graph_node_spec,
    _now,
    _offload,
    _part_logical_weight,
    _sleep_or_stop,
    logger,
)
from lmpool_runs.compilers import CompiledJob, CompilerRegistry, default_compiler_registry
from lmpool_runs.configuration import ApplicationConfig, configure_job
from lmpool_runs.configuration.capture import assert_configuration_identity
from lmpool_runs.configuration.runtime import resolve_runtime_configuration
from lmpool_runs.declarative import CompletionJobSpec, DeclarativeJobSpec, JobKind, parse_job_spec
from lmpool_runs.envelope import WorkloadEnvelope
from lmpool_runs.errors import (
    InvalidJobSpecError,
    JobNotCompleteError,
    LeaseConflictError,
    RunNotFoundError,
)
from lmpool_runs.evidence import EvidenceSnapshot
from lmpool_runs.graph_jobs import GraphNodeRunView
from lmpool_runs.limits import (
    SourceLimits,
)
from lmpool_runs.repository import RunRepository
from lmpool_runs.resolution import JobSourceResolver
from lmpool_runs.runtime import RuntimeConfig, RuntimeInputConfig
from lmpool_runs.service.adapters import (
    ExecutionContext,
    RepositoryCancellationWatch,
    RepositoryCheckpointSink,
    RunEngine,
)
from lmpool_runs.service.dependencies import (
    DependencyCoordinator,
)
from lmpool_runs.service.online import _cooling_retry_after, _is_cooling_exhaustion
from lmpool_runs.service.store import RepositoryRunStore, ResolvedSubmission
from lmpool_runs.stopping import (
    AcceptanceProgress,
    AcceptedResultTarget,
    ExclusionView,
    acceptance_progress,
)
from lmpool_runs.views import (
    _TERMINAL_RUN_STATUSES,
    AttemptDetailView,
    AttemptView,
    BallotView,
    DependencyEdgeView,
    FailureView,
    JobPreview,
    PartDetailView,
    PartView,
    PoolModelView,
    ProgressView,
    RerunSelection,
    RevisionView,
    RunAccepted,
    RunEvent,
    RunListView,
    RunMonitorView,
    RunResult,
    RunStatus,
    RunView,
    WorkStatus,
    WorkUnitDetailView,
    WorkUnitView,
    _percent,
    _pool_model_views,
)

if TYPE_CHECKING:
    from lmpool_runs.index import RunLocationRepository
    from lmpool_runs.service.batch import BatchExecutionAdapter
    from lmpool_runs.service.online import OnlineExecutionAdapter


class _PoolCacheEntry:
    __slots__ = ("fingerprint", "pool")

    def __init__(self, pool: OnlinePool | BatchPool, fingerprint: str) -> None:
        self.pool = pool
        self.fingerprint = fingerprint


_POOL_CONFIG_FIELDS = (
    "kind",
    "models",
    "policy",
    "tokenization",
    "trace_config",
    "circuit_breaker",
    "retry",
    "batch",
    "request_defaults",
    "execution",
    "planning",
    "decision_defaults",
)


def _assert_pool_payload_restorable(pool_config: PoolConfig, payload: Mapping[str, Any]) -> None:
    restored = parse_pool_config(payload, source="submitted pool revision", interpolate_env=False)

    def normalized(config: PoolConfig) -> tuple[Any, ...]:
        values: list[Any] = []
        for name in _POOL_CONFIG_FIELDS:
            value = getattr(config, name)
            if name == "trace_config" and value is not None:
                value = replace(value, root=str(value.root))
            values.append(value)
        return tuple(values)

    drifted = [
        name
        for name, expected, actual in zip(
            _POOL_CONFIG_FIELDS,
            normalized(pool_config),
            normalized(restored),
            strict=True,
        )
        if expected != actual
    ]
    if drifted:
        raise ConfigurationError(
            "The submitted pool configuration does not round-trip its stored payload "
            f"(changed fields: {', '.join(drifted)}); the run would not be restorable, "
            "so the submission is refused"
        )


class RunServiceBase:
    repository: RunRepository
    compilers: CompilerRegistry
    locations: RunLocationRepository | None
    online_adapter: OnlineExecutionAdapter
    batch_adapter: BatchExecutionAdapter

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
        self.repository = repository
        self._owns_repository = owns_repository
        self.compilers = compilers or default_compiler_registry()
        self.backends = dict(backends or {})
        self.application_config = application_config
        self.environment = effective_secret_env() if env is None else dict(env)
        if runtime_config is None and application_config is None and env is None:
            runtime_config = repository.runtime_config
        host = resolve_runtime_configuration(
            application_config,
            env=self.environment,
            cwd=Path.cwd(),
            runtime_config=runtime_config,
            document_ceiling=None
            if application_config is None
            else application_config.document_limits,
        ).config
        self.runtime_config = replace(
            host,
            inputs=RuntimeInputConfig(
                documents=host.inputs.documents if document_limits is None else document_limits,
                sources=host.inputs.sources if source_limits is None else source_limits,
            ),
        )
        if (
            repository.runtime_config.lease_document() != self.runtime_config.lease_document()
            or repository.runtime_config.sqlite != self.runtime_config.sqlite
        ):
            raise ConfigurationError(
                "Repository lease/SQLite policy does not match service runtime_config; "
                "construct RunRepository with that policy or use RunService.sqlite"
            )
        if locations is not None and locations.sqlite_config != self.runtime_config.sqlite:
            raise ConfigurationError(
                "Run index SQLite policy does not match service runtime_config"
            )
        self.source_limits = self.runtime_config.inputs.sources
        self.document_limits = self.runtime_config.inputs.documents
        self.providers = provider_registry or discovered_providers()
        self._injected_pools: dict[Path, OnlinePool | BatchPool] = {
            path.resolve(): pool for path, pool in (pools or {}).items()
        }
        self._pool_cache: dict[tuple[str, str], _PoolCacheEntry] = {}
        self._pool_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._owns_runtime = runtime is None
        self._runtime = runtime or PoolRuntime(initial_fill=self.runtime_config.quota.initial_fill)
        self.locations = locations
        self._restored_runs: dict[str, tuple[DeclarativeJobSpec, CompiledJob]] = {}
        self._run_store = RepositoryRunStore(repository)
        self._dependency_coordinator = DependencyCoordinator(self._run_store)
        self._engines: dict[str, RunEngine] = {}
        self._closed = False
        for pool in self._injected_pools.values():
            if getattr(pool, "forecast_provider", None) is None:
                pool.forecast_provider = repository

    @property
    def runtime(self) -> PoolRuntime:
        return self._runtime

    async def _storage(self, function: Any, /, *args: Any, **kwargs: Any) -> Any:
        return await _offload(function, *args, **kwargs)

    @classmethod
    def sqlite(
        cls,
        path: str | Path | None = None,
        *,
        locations: RunLocationRepository | None = None,
        runtime_config: RuntimeConfig | None = None,
        application_config: ApplicationConfig | None = None,
        env: Mapping[str, str] | None = None,
        **options: Any,
    ) -> Self:
        host = resolve_runtime_configuration(
            application_config,
            env=dict(os.environ if env is None else env),
            cwd=Path.cwd(),
            runtime_config=runtime_config,
            document_ceiling=None
            if application_config is None
            else application_config.document_limits,
        ).config
        selected = path if path is not None else host.state.path or Path(".lmpool/runs.db")
        repository = RunRepository(selected, runtime_config=host)
        try:
            return cls(
                repository,
                locations=locations,
                owns_repository=True,
                runtime_config=host,
                application_config=application_config,
                env=env,
                **options,
            )
        except BaseException:
            repository.close()
            raise

    def _assert_open(self) -> None:
        if self._closed:
            raise ConfigurationError("RunService is closed; it no longer accepts or advances work")

    async def submit(self, spec: DeclarativeJobSpec | CompletionJobSpec) -> RunAccepted:
        self._assert_open()
        if isinstance(spec, CompletionJobSpec):
            prepared = await self._storage(self._prepare_programmatic_submission, spec)
        else:
            if (
                spec.pool_path is None
                and spec.compile_pool_config is None
                and spec.kind != JobKind.GRAPH
            ):
                raise InvalidJobSpecError(f"{spec.kind} jobs require a pool")
            prepared = await self._storage(self._prepare_submission, spec)
        run_id = await self._run_store.accept_submission(prepared)
        self._restored_runs[run_id] = (prepared.spec, prepared.compiled)
        await self._register_location(run_id)
        logger.debug("lmpool.run.submitted", extra={"run_id": run_id})
        return RunAccepted(run_id)

    async def preview(self, spec: DeclarativeJobSpec) -> JobPreview:
        self._assert_open()
        async with AsyncExitStack() as resources:
            planning = asyncio.create_task(self._storage(self._preview, spec, resources))
            try:
                return await asyncio.shield(planning)
            except asyncio.CancelledError as cancelled:
                try:
                    await planning
                finally:
                    raise cancelled

    def _preview(self, spec: DeclarativeJobSpec, resources: AsyncExitStack) -> JobPreview:
        spec = configure_job(
            spec,
            application_config=self.application_config,
            runtime_config=self.runtime_config,
            env=self.environment,
            provider_registry=self.providers,
            registry=self.compilers,
            document_limits=self.document_limits,
            base_path=Path(os.path.abspath(self.repository.path.parent)),
        )
        pool_config = spec.compile_pool_config
        compiled = self.compilers.compile(replace(spec, compile_pool_config=pool_config))
        dependencies = tuple(
            DependencyEdgeView(dependency, part_id, "part")
            for part_id, needs in compiled.dependencies.items()
            for dependency in needs
        )
        logical_items = tuple(
            (part.id, _part_logical_weight(part)) for part in compiled.request.parts
        ) or (("result", 1),)
        if pool_config is None:
            if spec.kind != JobKind.GRAPH:
                raise InvalidJobSpecError(f"{spec.kind} jobs require a pool")
            jobs = spec.raw.get("jobs")
            if not isinstance(jobs, Mapping):
                raise InvalidJobSpecError("graph jobs must define jobs")
            root = spec.document_path.parent if spec.document_path else Path.cwd()
            node_plans: dict[str, Any] = {}
            node_weights: list[tuple[str, int]] = []
            model_views: dict[tuple[str, str, str], PoolModelView] = {}
            for node_id, node in jobs.items():
                if not isinstance(node_id, str) or not isinstance(node, Mapping):
                    raise InvalidJobSpecError("graph jobs must be a string-to-mapping object")
                node_spec = _graph_node_spec(spec, node_id, node, root)
                if node_spec.compile_pool_config is None:
                    raise InvalidJobSpecError(f"graph node {node_id!r} requires a pool")
                node_pool_config = node_spec.compile_pool_config
                node_compiled = compiled.graph_node_jobs[node_id]
                node_pool = build_runtime_pool(
                    node_pool_config,
                    source_path=node_spec.pool_path,
                    backends=self.backends,
                    forecast_provider=self.repository,
                    runtime=self._runtime,
                    provider_registry=self.providers,
                )
                resources.push_async_callback(node_pool.aclose)
                node_request = node_compiled.provider_request()
                node_plans[node_id] = (
                    {} if node_request is None else json_value(node_pool.explain(node_request))
                )
                node_weights.append(
                    (
                        node_id,
                        sum(_part_logical_weight(part) for part in node_compiled.request.parts)
                        or 1,
                    )
                )
                for model in _pool_model_views(node_pool_config.raw):
                    model_views[(model.name, model.provider, model.model)] = model
            return JobPreview(
                name=spec.name,
                kind=spec.kind,
                pool_kind=GRAPH_POOL_KIND,
                logical_items=tuple(node_weights),
                dependencies=dependencies,
                models=tuple(model_views.values()),
                plan={"nodes": node_plans},
            )
        pool = build_runtime_pool(
            pool_config,
            source_path=spec.pool_path,
            backends=self.backends,
            forecast_provider=self.repository,
            runtime=self._runtime,
            provider_registry=self.providers,
        )
        resources.push_async_callback(pool.aclose)
        provider_request = compiled.provider_request()
        explained = None if provider_request is None else pool.explain(provider_request)
        return JobPreview(
            name=spec.name,
            kind=spec.kind,
            pool_kind=pool_config.kind.value,
            logical_items=logical_items,
            dependencies=dependencies,
            models=_pool_model_views(pool_config.raw),
            plan={} if explained is None else cast(Mapping[str, Any], json_value(explained)),
        )

    async def _register_location(self, run_id: str) -> None:
        if self.locations is not None:
            await self._storage(self.locations.register, run_id, self.repository.path)

    def _prepare_programmatic_submission(self, spec: CompletionJobSpec) -> ResolvedSubmission:
        pool_config = spec.pool_config
        pool_payload = dump_pool_config(pool_config)
        _assert_pool_payload_restorable(pool_config, pool_payload)
        document = {
            "name": spec.name,
            "kind": JobKind.COMPLETION.value,
            "state": {"backend": "sqlite", "path": str(self.repository.path)},
            "job": {
                "messages": [
                    {"role": message.role, "content": message.content} for message in spec.messages
                ],
                "parts": [
                    {
                        "id": part.id,
                        "content": part.content,
                        "splittable": part.splittable,
                        "metadata": json_value(part.metadata),
                        "reduction": json_value(part.reduction),
                    }
                    for part in spec.parts
                ],
                "request": spec.request_options.to_config_dict(),
                "splittable": spec.splittable,
                "reduction": json_value(spec.reduction),
            },
        }
        if (
            spec.execution.stop_after_accepted is not None
            or spec.execution.max_parallel_parts is not None
            or spec.execution.metadata
        ):
            document["execution"] = spec.execution.document()
        resolved_spec = parse_job_spec(
            {**document, "resolved_pool": pool_payload},
            base_path=Path(os.path.abspath(self.repository.path.parent)),
            allow_missing_pool=True,
        )
        return replace(self._prepare_submission(resolved_spec), document=None)

    def _prepare_submission(self, spec: DeclarativeJobSpec) -> ResolvedSubmission:
        spec = configure_job(
            spec,
            application_config=self.application_config,
            runtime_config=self.runtime_config,
            env=self.environment,
            provider_registry=self.providers,
            registry=self.compilers,
            document_limits=self.document_limits,
            base_path=Path(os.path.abspath(self.repository.path.parent)),
        )
        pool_config = spec.compile_pool_config
        if pool_config is not None:
            validate_pool_options(pool_config, provider_registry=self.providers)
        pool_kind = GRAPH_POOL_KIND if pool_config is None else pool_config.kind.value
        root = spec.document_path.parent if spec.document_path else Path.cwd()
        resolver = JobSourceResolver(
            root,
            limits=self.source_limits,
            document_limits=self.document_limits,
        )
        resolved_document = self.compilers.resolve_document(spec, resolver)
        resolved_spec = parse_job_spec(resolved_document, base_path=root, allow_missing_pool=True)
        compiled = self.compilers.compile(
            replace(
                resolved_spec,
                compile_pool_config=pool_config,
                document_limits=self.document_limits,
            )
        )
        if pool_config is not None:
            _assert_pool_payload_restorable(pool_config, pool_config.raw)
        envelope = WorkloadEnvelope(
            kind=spec.kind,
            compiler=self.compilers.restoration_identity(spec.kind),
            resolved_document=resolved_document,
            semantic_identity=_compiled_semantics(compiled),
            validator_id=compiled.validator_id,
            dependency_materializer_id=compiled.dependency_materializer_id,
            ballot_extractor_id=compiled.ballot_extractor_id,
            provenance=tuple(
                {"target": source.target, "source": source.source} for source in resolver.provenance
            ),
            captured_at=_now(),
        )
        return ResolvedSubmission(
            spec=resolved_spec,
            compiled=compiled,
            pool_kind=pool_kind,
            envelope=envelope,
            pool_payload={} if pool_config is None else pool_config.raw,
            document=spec.raw,
        )

    async def status(self, run_id: str) -> RunView:
        return await self._run_store.status(run_id)

    async def list_runs(self, *, limit: int | None = None, offset: int = 0) -> RunListView:
        if limit is None:
            limit = self.runtime_config.export.list_limit
        return await self._run_store.list_runs(limit=limit, offset=offset)

    async def progress(self, run_id: str) -> Any:
        (
            kind,
            part_counts,
            unit_counts,
            attempt_counts,
            total_weight,
            terminal_weight,
            succeeded_weight,
        ) = await self._run_store.progress_counts(run_id)
        progress = ProgressView(
            run_id,
            part_counts,
            unit_counts,
            attempt_counts,
            total_weight,
            terminal_weight,
            succeeded_weight,
            _percent(terminal_weight, total_weight),
            _percent(succeeded_weight, total_weight),
            acceptance=await self.acceptance(run_id),
        )
        return self.compilers.project_progress(kind, progress)

    async def parts(self, run_id: str) -> tuple[PartView, ...]:
        return await self._run_store.parts(run_id)

    async def exclusions(self, run_id: str) -> tuple[ExclusionView, ...]:
        return await self._run_store.exclusions(run_id)

    async def graph_node_runs(self, run_id: str) -> tuple[GraphNodeRunView, ...]:
        return await self._run_store.graph_node_runs(run_id)

    async def acceptance(self, run_id: str) -> AcceptanceProgress | None:
        envelope = await self._run_store.envelope(run_id)
        target_data = envelope.semantic_identity.get("acceptance_target")
        if target_data is None:
            return None
        if not isinstance(target_data, Mapping):
            raise ConfigurationError("captured acceptance target must be a mapping")
        target = AcceptedResultTarget(target_data["count"], tuple(target_data["part_ids"]))
        return acceptance_progress(
            target,
            tuple(
                item.part_id
                for item in await self.parts(run_id)
                if item.status is WorkStatus.SUCCEEDED and item.output is not None
            ),
            await self.exclusions(run_id),
        )

    async def part_details(self, run_id: str) -> tuple[PartDetailView, ...]:
        return await self._run_store.part_details(run_id)

    async def failures(self, run_id: str) -> tuple[FailureView, ...]:
        return await self._run_store.failures(run_id)

    async def attempts(self, run_id: str) -> tuple[AttemptView, ...]:
        return await self._run_store.attempts(run_id)

    async def attempt_details(self, run_id: str) -> tuple[AttemptDetailView, ...]:
        return await self._run_store.attempt_details(run_id)

    async def work_units(self, run_id: str) -> tuple[WorkUnitView, ...]:
        return await self._run_store.work_units(run_id)

    async def work_unit_details(self, run_id: str) -> tuple[WorkUnitDetailView, ...]:
        return await self._run_store.work_unit_details(run_id)

    async def monitor(self, run_id: str) -> RunMonitorView:
        return await self._run_store.monitor(run_id)

    async def events(
        self, run_id: str, *, after_sequence: int = 0, limit: int | None = None
    ) -> tuple[RunEvent, ...]:
        if limit is None:
            limit = self.runtime_config.export.event_query_limit
        return await self._run_store.events(run_id, after_sequence=after_sequence, limit=limit)

    async def revisions(self, run_id: str) -> tuple[RevisionView, ...]:
        return await self._run_store.revisions(run_id)

    async def project_current(self, run_id: str) -> object:
        status = await self.status(run_id)
        items = {
            part.part_id: part.output
            for part in await self.parts(run_id)
            if part.output is not None
        }
        snapshot = RunResult(run_id, status.status, items, await self.failures(run_id))
        return self.compilers.project_result(status.kind, snapshot)

    async def annotations(self, run_id: str, *, by_record: bool = False) -> object:
        records = await self.project_current(run_id)
        if not by_record:
            return records
        if not isinstance(records, (tuple, list)):
            raise ConfigurationError("This projection does not expose id-keyed records")
        keyed: dict[str, Mapping[str, Any]] = {}
        for record in records:
            if not isinstance(record, Mapping):
                raise ConfigurationError("This projection does not expose id-keyed records")
            normalized = cast(Mapping[str, Any], record)
            record_id = normalized.get("id")
            if not isinstance(record_id, str):
                raise ConfigurationError("This projection does not expose id-keyed records")
            keyed[record_id] = normalized
        return keyed

    async def judges(self, run_id: str) -> object:
        return await self.project_current(run_id)

    async def graph(self, run_id: str) -> object:
        return await self.project_current(run_id)

    async def ballots(self, run_id: str) -> tuple[BallotView, ...]:
        return await self._run_store.ballots(run_id)

    async def evidence_snapshot(self, run_id: str) -> EvidenceSnapshot:
        return await self._storage(self.repository.evidence_snapshot, run_id)

    async def result(self, run_id: str, *, part: str | None = None) -> Any:
        status = await self.status(run_id)
        if status.status not in {RunStatus.SUCCEEDED, RunStatus.PARTIALLY_FAILED}:
            raise JobNotCompleteError(f"Run {run_id} is {status.status.value}")
        parts = await self.parts(run_id)
        items = {
            item.part_id: item.output
            for item in parts
            if item.output is not None and (part is None or item.part_id == part)
        }
        if part is not None and part not in items:
            raise RunNotFoundError(run_id, f"Run {run_id} has no accepted result for part {part!r}")
        result = RunResult(
            run_id,
            status.status,
            items,
            await self.failures(run_id),
            exclusions=await self.exclusions(run_id),
            acceptance=await self.acceptance(run_id),
        )
        compiler = self.compilers.compiler(status.kind)
        compiled = None
        if callable(getattr(compiler, "project_compiled_result", None)) or (
            part is not None and callable(getattr(compiler, "project_compiled_part_result", None))
        ):
            _, compiled = await self._storage(self._restore_run, run_id)
            result = replace(
                result,
                ballots=await self.ballots(run_id),
                parts=tuple(item for item in parts if item.part_id in items),
                work_units=tuple(
                    unit for unit in await self.work_units(run_id) if unit.part_id in items
                ),
            )
            if status.kind == JobKind.GRAPH:
                evidence = await self.evidence_snapshot(run_id)
                if (
                    evidence.generation != status.generation
                    or evidence.status != status.status.value
                ):
                    raise RunIntegrityError("graph changed while reading its result")
                accepted = {item.part_id: item for item in evidence.parts}
                for item in result.parts:
                    current = accepted.get(item.part_id)
                    if (
                        current is None
                        or current.status != item.status.value
                        or current.output_revision != item.output_revision
                        or current.output_hash
                        != hashlib.sha256(items[item.part_id].encode("utf-8")).hexdigest()
                    ):
                        raise RunIntegrityError("graph output changed while reading its result")
                result = replace(result, child_associations=evidence.children)
        return self.compilers.project_result(status.kind, result, compiled=compiled, part=part)

    async def resume(self, run_id: str) -> None:
        spec = await self._storage(self._restore_spec, run_id)
        if not spec.resume.enabled:
            raise ConfigurationError(f"Run {run_id} has resume disabled")
        await self.rerun(run_id, selection=RerunSelection.FAILED)

    async def rerun(
        self,
        run_id: str,
        *,
        selection: RerunSelection = RerunSelection.FAILED,
        parts: Sequence[str] = (),
        pool_path: str | Path | None = None,
    ) -> None:
        lease_owner = f"rerun:{uuid.uuid4().hex}"
        if not await self._run_store.claim(run_id, lease_owner):
            raise LeaseConflictError(
                f"Run {run_id} is actively owned by a worker; retry rerun after it settles"
            )
        try:
            generation = (await self.status(run_id)).generation
            live_batches = await self.batch_adapter.live_provider_batches(run_id, generation)
            if live_batches:
                raise LeaseConflictError(
                    f"Run {run_id} generation {generation} still owns nonterminal provider "
                    f"batches for parts: {', '.join(live_batches)}. Wait for them to settle, "
                    "or cancel the run and let the worker settle cancellation before rerunning."
                )
            spec, compiled = await self._restored_run(run_id)
            if pool_path is not None:
                replacement = await self._storage(Path(pool_path).resolve)
                pool_config = await self._storage(
                    load_pool_config, replacement, limits=self.document_limits, env=self.environment
                )
                if pool_config.raw.get("request_defaults"):
                    raise ConfigurationError(
                        "replacement pools cannot change immutable job request options; "
                        "remove request_defaults from the replacement pool"
                    )
                from lmpool.config import resolve_pool_connections

                pool_config = await self._storage(
                    resolve_pool_connections,
                    pool_config,
                    registry=self.providers,
                    env=self.environment,
                    limits=self.document_limits,
                )
                revision_validator = getattr(
                    self.compilers.compiler(spec.kind), "validate_pool_revision", None
                )
                if callable(revision_validator):
                    await self._storage(revision_validator, compiled, pool_config)
                candidate_pool = await self._storage(
                    build_runtime_pool,
                    pool_config,
                    source_path=replacement,
                    backends=self.backends,
                    forecast_provider=self.repository,
                    runtime=self._runtime,
                    provider_registry=self.providers,
                )
                try:
                    provider_request = compiled.provider_request()
                    if provider_request is not None:
                        await self._storage(candidate_pool.explain, provider_request)
                except ModelFitError as exc:
                    raise ConfigurationError(
                        f"Rerun pool {replacement} cannot fit the stored compiled workload. "
                        "Use a pool with compatible capacity; annotation batch composition and "
                        "other semantic work boundaries remain fixed within a run. "
                        f"Planner detail: {exc}"
                    ) from exc
                finally:
                    await candidate_pool.aclose()
                spec = replace(spec, pool_path=replacement)
                await self._run_store.record_revision(
                    run_id,
                    spec=spec,
                    pool_payload=pool_config.raw,
                    compiled=compiled,
                )
            await self._run_store.prepare_rerun(
                run_id,
                selection,
                parts,
                lease_owner=lease_owner,
            )
            self._restored_runs[run_id] = (spec, compiled)
        finally:
            await self._run_store.release(run_id, lease_owner)

    async def request_cancel(self, run_id: str) -> None:
        view = await self.status(run_id)
        if view.status in _TERMINAL_RUN_STATUSES:
            raise ConfigurationError(f"Run {run_id} is already terminal ({view.status.value})")
        await self._run_store.transition_run(
            run_id,
            RunStatus.CANCEL_REQUESTED,
            expected_generation=view.generation,
        )

    async def advance(self, run_id: str) -> None:
        self._assert_open()
        worker_id = uuid.uuid4().hex
        logger.debug("lmpool.run.claim.started", extra={"run_id": run_id})
        claiming = asyncio.create_task(self._run_store.claim(run_id, worker_id))
        initial_status: asyncio.Task[RunView] | None = None
        original_error: BaseException | None = None
        try:
            if not await asyncio.shield(claiming):
                return
            logger.debug("lmpool.run.claim.succeeded", extra={"run_id": run_id})
            initial_status = asyncio.create_task(self.status(run_id))
            generation = (await asyncio.shield(initial_status)).generation
            with self._run_store.worker_scope(run_id, worker_id, generation):
                await self._advance_owned(run_id, generation, worker_id)
        except BaseException as exc:
            original_error = exc
            raise
        finally:
            cleanup = asyncio.create_task(
                self._settle_claim(run_id, worker_id, claiming, initial_status)
            )
            cancellation: asyncio.CancelledError | None = None
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError as exc:
                    if cancellation is None:
                        cancellation = exc
            cleanup.result()
            if original_error is None and cancellation is not None:
                raise cancellation

    async def _settle_claim(
        self,
        run_id: str,
        worker_id: str,
        claiming: asyncio.Task[bool],
        initial_status: asyncio.Task[RunView] | None,
    ) -> None:
        await asyncio.gather(claiming, return_exceptions=True)
        if initial_status is not None:
            await asyncio.gather(initial_status, return_exceptions=True)
        if not claiming.cancelled() and claiming.exception() is None and not claiming.result():
            return
        try:
            await self._run_store.release(run_id, worker_id)
        except Exception:
            logger.exception(
                "lmpool.worker.release_failed",
                extra={"run_id": run_id, "worker_id": worker_id},
            )

    async def _advance_owned(self, run_id: str, generation: int, worker_id: str) -> None:
        heartbeat = asyncio.create_task(self._heartbeat(run_id, worker_id))
        execution = asyncio.create_task(self._advance_claimed(run_id, generation, worker_id))
        cancellation: asyncio.CancelledError | None = None
        try:
            done, _ = await asyncio.wait(
                (execution, heartbeat), return_when=asyncio.FIRST_COMPLETED
            )
            if execution in done:
                await execution
            else:
                await heartbeat
        except (GenerationMismatchError, WorkerLeaseError):
            logger.exception(
                "lmpool.worker.lease_lost",
                extra={
                    "run_id": run_id,
                    "worker_id": worker_id,
                    "generation": generation,
                },
            )
        except asyncio.CancelledError as exc:
            cancellation = exc
            raise
        except Exception as exc:
            logger.exception(
                "lmpool.worker.run_failed",
                extra={"run_id": run_id, "code": type(exc).__name__},
            )
            failure_status_code, failure_provider_code, failure_retry_after = _failure_detail(exc)
            try:
                await self._run_store.assert_lease(run_id, worker_id)
                live_provider_batches = await self.batch_adapter.live_provider_batches(
                    run_id, generation
                )
                await self._run_store.record_failure(
                    run_id,
                    code=type(exc).__name__,
                    stage="lifecycle",
                    message=str(exc),
                    retryable=bool(live_provider_batches),
                    expected_generation=generation,
                    status_code=failure_status_code,
                    provider_code=failure_provider_code,
                    retry_after_seconds=failure_retry_after,
                )
                if live_provider_batches:
                    await self._run_store.transition_run(
                        run_id,
                        RunStatus.WAITING,
                        expected_generation=generation,
                    )
                    await self._run_store.defer(
                        run_id,
                        SETTLEMENT_RETRY_SECONDS,
                        expected_generation=generation,
                    )
                    logger.warning(
                        "lmpool.worker.failure_deferred_for_provider_settlement",
                        extra={
                            "run_id": run_id,
                            "generation": generation,
                            "parts": live_provider_batches,
                        },
                    )
                else:
                    await self._run_store.transition_run(
                        run_id,
                        RunStatus.FAILED,
                        expected_generation=generation,
                    )
            except (GenerationMismatchError, WorkerLeaseError):
                logger.warning(
                    "lmpool.worker.stale_failure_ignored",
                    extra={"run_id": run_id, "generation": generation},
                )
        finally:
            execution.cancel()
            heartbeat.cancel()
            cleanup = asyncio.create_task(self._settle_advance(run_id, execution, heartbeat))
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError as exc:
                    if cancellation is None:
                        cancellation = exc
            cleanup.result()
            if cancellation is not None:
                raise cancellation

    async def _settle_advance(
        self,
        run_id: str,
        execution: asyncio.Task[None],
        heartbeat: asyncio.Task[None],
    ) -> None:
        await asyncio.gather(execution, heartbeat, return_exceptions=True)
        try:
            if (await self.status(run_id)).status in _TERMINAL_RUN_STATUSES:
                await self._evict_run_pools(run_id)
        except Exception:
            logger.debug("lmpool.worker.pool_evict_skipped", extra={"run_id": run_id})

    async def _heartbeat(self, run_id: str, worker_id: str) -> None:
        lease = self.runtime_config.worker.lease
        while True:
            await asyncio.sleep(lease.heartbeat_interval_seconds)
            for failure_count in range(1, lease.max_failures + 1):
                try:
                    await self._run_store.heartbeat(run_id, worker_id)
                    break
                except WorkerLeaseError:
                    raise
                except sqlite3.OperationalError as exc:
                    logger.warning(
                        "lmpool.worker.heartbeat_retry",
                        extra={
                            "run_id": run_id,
                            "worker_id": worker_id,
                            "failure_count": failure_count,
                        },
                    )
                    if failure_count == lease.max_failures:
                        raise WorkerLeaseError(
                            f"Worker {worker_id} could not renew run {run_id} after "
                            f"{failure_count} attempts"
                        ) from exc
                    await asyncio.sleep(lease.retry_interval_seconds)

    def _engine_for(self, pool_kind: str) -> RunEngine:
        try:
            return self._engines[pool_kind]
        except KeyError:
            raise ConfigurationError(
                f"No execution adapter is registered for pool kind {pool_kind!r}; "
                "the service assembly is incomplete"
            ) from None

    async def _advance_claimed(self, run_id: str, generation: int, worker_id: str) -> None:
        view = await self.status(run_id)
        if view.generation != generation:
            raise GenerationMismatchError(
                f"Run {run_id} advanced from generation {generation} to {view.generation}"
            )
        if view.status in _TERMINAL_RUN_STATUSES:
            return
        engine = self._engine_for(view.pool_kind)
        if view.status is RunStatus.CANCEL_REQUESTED:
            if not await engine.cancel_provider_work(run_id, generation, worker_id):
                return
            for part in await self.parts(run_id):
                if part.status not in {WorkStatus.SUCCEEDED, WorkStatus.CANCELLED}:
                    await self._run_store.cancel_running_attempts(
                        run_id,
                        part.part_id,
                        expected_generation=generation,
                    )
                    await self._run_store.transition_part(
                        run_id,
                        part.part_id,
                        WorkStatus.CANCELLED,
                        expected_generation=generation,
                    )
            await self._run_store.transition_run(
                run_id,
                RunStatus.CANCELLED,
                expected_generation=generation,
            )
            return
        if view.status in {
            RunStatus.RUNNING,
            RunStatus.PLANNING,
            RunStatus.READY,
        }:
            await self._run_store.reconcile_interrupted(run_id, expected_generation=generation)
        logger.debug("lmpool.run.restore.started", extra={"run_id": run_id})
        spec, compiled = await self._restored_run(run_id)
        logger.debug("lmpool.run.restore.succeeded", extra={"run_id": run_id})
        await engine.execute_restored(run_id, generation, spec, compiled, worker_id)

    async def _settle_part_failure(
        self,
        run_id: str,
        part_id: str,
        generation: int,
        exc: BaseException,
        pool: OnlinePool | BatchPool | None,
    ) -> bool:
        if pool is not None and _is_cooling_exhaustion(exc):
            retry_after = _cooling_retry_after(pool)
            if retry_after is not None:
                await self._run_store.transition_part(
                    run_id,
                    part_id,
                    WorkStatus.PENDING,
                    expected_generation=generation,
                )
                await self._run_store.defer(
                    run_id,
                    max(retry_after, COOLING_RETRY_FLOOR_SECONDS),
                    expected_generation=generation,
                )
                logger.info(
                    "lmpool.part.cooling_deferred",
                    extra={
                        "run_id": run_id,
                        "part_id": part_id,
                        "generation": generation,
                        "retry_after_seconds": retry_after,
                    },
                )
                return False

        attempt = await self._run_store.running_attempt(
            run_id, part_id, expected_generation=generation
        )
        status_code, provider_code, retry_after_seconds = _failure_detail(exc)
        if attempt is not None:
            await self._run_store.finish_attempt(
                attempt,
                status=WorkStatus.FAILED.value,
                failure_code=type(exc).__name__,
                message=str(exc),
                retryable=False,
                stage=_failure_stage(exc),
                status_code=status_code,
                provider_code=provider_code,
                retry_after_seconds=retry_after_seconds,
            )
        else:
            await self._run_store.record_failure(
                run_id,
                code=type(exc).__name__,
                stage=_failure_stage(exc),
                message=str(exc),
                retryable=False,
                part_id=part_id,
                expected_generation=generation,
                status_code=status_code,
                provider_code=provider_code,
                retry_after_seconds=retry_after_seconds,
            )
        await self._run_store.transition_part(
            run_id,
            part_id,
            WorkStatus.FAILED,
            failure_code=type(exc).__name__,
            expected_generation=generation,
        )
        return True

    def _restore_spec(self, run_id: str) -> DeclarativeJobSpec:
        envelope = self.repository.envelope(run_id)
        self.compilers.compiler_for_restoration(envelope.kind, envelope.compiler)
        assert_configuration_identity(envelope.resolved_document, self.compilers)
        return parse_job_spec(
            envelope.resolved_document,
            base_path=Path.cwd(),
            allow_missing_pool=True,
        )

    def _restore_run(self, run_id: str) -> tuple[DeclarativeJobSpec, CompiledJob]:
        spec = self._restore_spec(run_id)
        self.compilers.assert_restorable(spec)
        pool_payload = (
            None if spec.kind == JobKind.GRAPH else self.repository.initial_pool_payload(run_id)
        )
        pool_config = (
            None
            if pool_payload is None
            else parse_pool_config(
                pool_payload,
                source=f"run {run_id} initial pool revision",
                interpolate_env=False,
            )
        )
        compiled = self.compilers.compile(replace(spec, compile_pool_config=pool_config))
        self._assert_recovery_integrity(run_id, spec, pool_payload or {}, compiled)
        return spec, compiled

    def _assert_recovery_integrity(
        self,
        run_id: str,
        spec: DeclarativeJobSpec,
        pool_payload: Mapping[str, Any],
        compiled: CompiledJob,
    ) -> None:
        expected = self.repository.submission_semantic_fingerprint(run_id)
        actual = _fingerprint(_semantic_payload(spec, pool_payload, compiled))
        if actual != expected:
            raise RunIntegrityError(
                f"Run {run_id} restored semantics do not match the submitted revision. "
                "The persisted workload envelope is corrupt or the installed compiler does "
                "not reproduce the recorded behavior; refusing to execute different work "
                "under the same revision. Accepted checkpoints, costs, and results are "
                "preserved."
            )

    async def _restored_run(self, run_id: str) -> tuple[DeclarativeJobSpec, CompiledJob]:
        restored = self._restored_runs.get(run_id)
        if restored is None:
            restored = await self._storage(self._restore_run, run_id)
            self._restored_runs[run_id] = restored
        return restored

    async def _pool_for(self, run_id: str, pool_path: Path | None) -> OnlinePool | BatchPool:
        if pool_path is not None:
            resolved_path = await self._storage(Path(pool_path).resolve)
            injected = self._injected_pools.get(resolved_path)
            if injected is not None:
                return injected
        payload = await self._run_store.active_pool_payload(run_id)
        config = await self._storage(
            parse_pool_config,
            payload,
            source=f"run {run_id} active pool revision",
            interpolate_env=False,
        )
        return await self._pool_from_config(run_id, config)

    async def _pool_for_graph_node(
        self, run_id: str, node_id: str, node_spec: DeclarativeJobSpec
    ) -> OnlinePool | BatchPool:
        if node_spec.pool_path is not None:
            injected = self._injected_pools.get(node_spec.pool_path)
            if injected is not None:
                return injected
        config = node_spec.compile_pool_config
        if config is None:
            raise ConfigurationError(
                f"Graph node {node_id!r} has no resolved pool payload; "
                "its workload envelope cannot reconstruct the node pool"
            )
        return await self._pool_from_config(run_id, config, node_id=node_id)

    async def _pool_from_config(
        self,
        run_id: str,
        config: PoolConfig,
        *,
        node_id: str | None = None,
    ) -> OnlinePool | BatchPool:
        key = (run_id, node_id or "")
        fingerprint = canonical_hash(_jsonable(config.raw))
        lock = self._pool_locks.setdefault(key, asyncio.Lock())
        async with lock:
            entry = self._pool_cache.get(key)
            if entry is not None and entry.fingerprint == fingerprint:
                return entry.pool
            pool = await self._storage(
                build_runtime_pool,
                config,
                backends=self.backends,
                forecast_provider=self.repository,
                runtime=self._runtime,
                provider_registry=self.providers,
            )
            if entry is not None:
                await entry.pool.aclose()
            self._pool_cache[key] = _PoolCacheEntry(pool, fingerprint)
            return pool

    async def _evict_run_pools(self, run_id: str) -> None:
        for key in [key for key in self._pool_cache if key[0] == run_id]:
            entry = self._pool_cache.pop(key)
            await entry.pool.aclose()

    async def _close_owned_pools(self, failures: list[Exception]) -> bool:
        cancelled = False
        for key in list(self._pool_cache):
            entry = self._pool_cache.pop(key)
            try:
                await entry.pool.aclose()
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                failures.append(exc)
        return cancelled

    async def _execution_context(
        self, run_id: str, generation: int, worker_id: str
    ) -> ExecutionContext:
        revision = await self._run_store.active_revision(run_id)
        return ExecutionContext(
            run_id=run_id,
            generation=generation,
            revision=revision,
            worker_id=worker_id,
            cancellation=RepositoryCancellationWatch(self._run_store, run_id),
            checkpoints=RepositoryCheckpointSink(self._run_store, run_id, generation),
        )

    async def work_once(self) -> tuple[str, ...]:
        run_ids = await self._run_store.runnable()
        for run_id in run_ids:
            await self.advance(run_id)
        return run_ids

    async def _finalize_run(self, run_id: str, generation: int) -> None:
        live_provider_batches = await self.batch_adapter.live_provider_batches(run_id, generation)
        if live_provider_batches:
            for part_id in live_provider_batches:
                await self._run_store.transition_part(
                    run_id,
                    part_id,
                    WorkStatus.PENDING,
                    expected_generation=generation,
                )
            await self._run_store.transition_run(
                run_id,
                RunStatus.WAITING,
                expected_generation=generation,
            )
            await self._run_store.defer(
                run_id,
                SETTLEMENT_RETRY_SECONDS,
                expected_generation=generation,
            )
            return
        parts = await self.parts(run_id)
        succeeded = sum(part.status is WorkStatus.SUCCEEDED for part in parts)
        failed = any(part.status in {WorkStatus.FAILED, WorkStatus.BLOCKED} for part in parts)
        cancelled = any(part.status is WorkStatus.CANCELLED for part in parts)
        cancel_requested = (await self.status(run_id)).status is RunStatus.CANCEL_REQUESTED
        final = (
            RunStatus.CANCELLED
            if cancelled or cancel_requested
            else RunStatus.PARTIALLY_FAILED
            if failed and succeeded
            else RunStatus.FAILED
            if failed
            else RunStatus.SUCCEEDED
        )
        await self._run_store.transition_run(
            run_id,
            final,
            expected_generation=generation,
        )

    async def work_forever(
        self,
        *,
        poll_interval_seconds: float | None = None,
        stop: asyncio.Event | None = None,
    ) -> None:
        poll_interval_seconds = (
            self.runtime_config.worker.poll_interval_seconds
            if poll_interval_seconds is None
            else poll_interval_seconds
        )
        require_finite_number(
            poll_interval_seconds,
            "poll_interval_seconds",
            error_cls=ValueError,
            exclusive_minimum=0,
        )
        while stop is None or not stop.is_set():
            await self.work_once()
            await _sleep_or_stop(stop, poll_interval_seconds)

    async def watch(
        self, run_id: str, *, poll_interval_seconds: float | None = None
    ) -> AsyncIterator[RunView]:
        poll_interval_seconds = (
            self.runtime_config.watch.poll_interval_seconds
            if poll_interval_seconds is None
            else poll_interval_seconds
        )
        require_finite_number(
            poll_interval_seconds,
            "poll_interval_seconds",
            error_cls=ValueError,
            exclusive_minimum=0,
        )
        previous: tuple[RunStatus, str] | None = None
        while True:
            view = await self.status(run_id)
            marker = (view.status, view.updated_at)
            if marker != previous:
                yield view
                previous = marker
            if view.status in _TERMINAL_RUN_STATUSES:
                return
            await asyncio.sleep(poll_interval_seconds)

    async def watch_events(
        self,
        run_id: str,
        *,
        after_sequence: int = 0,
        poll_interval_seconds: float | None = None,
    ) -> AsyncIterator[RunEvent]:
        if after_sequence < 0:
            raise ValueError("after_sequence must be non-negative")
        poll_interval_seconds = (
            self.runtime_config.watch.poll_interval_seconds
            if poll_interval_seconds is None
            else poll_interval_seconds
        )
        require_finite_number(
            poll_interval_seconds,
            "poll_interval_seconds",
            error_cls=ValueError,
            exclusive_minimum=0,
        )
        cursor = after_sequence
        while True:
            events = await self.events(run_id, after_sequence=cursor)
            for event in events:
                cursor = event.sequence
                yield event
            monitor = await self.monitor(run_id)
            if (
                monitor.run.status in _TERMINAL_RUN_STATUSES
                and cursor >= monitor.latest_event_sequence
            ):
                return
            await asyncio.sleep(poll_interval_seconds)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        failures: list[Exception] = []
        cancelled = await self._close_owned_pools(failures)
        if self._owns_runtime:
            try:
                await self._runtime.aclose()
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                failures.append(exc)
        if self._owns_repository:
            try:
                await self._storage(self.repository.close)
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                failures.append(exc)
        if cancelled:
            raise asyncio.CancelledError
        if failures:
            raise ExceptionGroup("RunService close failed for some owned resources", failures)

    async def close(self) -> None:
        await self.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()
