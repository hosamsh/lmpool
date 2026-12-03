
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from lmpool.errors import ConfigurationError
from lmpool.pool import OnlinePool
from lmpool.request import Message, Part
from lmpool_batch.models import BatchJobSnapshot
from lmpool_batch.pool import BatchPool

from lmpool_runs._shared import (
    COOLING_RETRY_FLOOR_SECONDS,
    GenerationMismatchError,
    WorkerLeaseError,
    _failure_stage,
    _graph_node_spec,
    _offload,
)
from lmpool_runs.ballots import extract_ballots
from lmpool_runs.compilers import CompiledJob, CompilerRegistry
from lmpool_runs.declarative import DeclarativeJobSpec
from lmpool_runs.service.adapters import (
    AdvanceCompleted,
    AdvanceDeferred,
    AdvanceFailed,
    AdvanceResult,
    BatchAxisOperations,
    ContextFactory,
    ExecutionContext,
    ExecutionError,
    FinalizeRun,
    NodePoolResolver,
    PartFailureSettler,
    RestoredRunSource,
)
from lmpool_runs.service.dependencies import DependencyCoordinator, DependencyScheduling
from lmpool_runs.service.graph_jobs import GraphJobExecutor
from lmpool_runs.service.online import _cooling_retry_after
from lmpool_runs.service.store import RunStore
from lmpool_runs.views import _TERMINAL_BATCH_STATUSES, PartView, RunStatus, WorkStatus


class _GraphNodeAdapter:
    __slots__ = ("_adapter", "_by_id", "_dependencies", "_root", "_spec")

    def __init__(
        self,
        adapter: GraphExecutionAdapter,
        spec: DeclarativeJobSpec,
        parts_by_id: Mapping[str, Part],
        dependencies: Mapping[str, tuple[str, ...]],
        root: Path,
    ) -> None:
        self._adapter = adapter
        self._spec = spec
        self._by_id = parts_by_id
        self._dependencies = dependencies
        self._root = root

    async def advance_part(self, context: ExecutionContext, part_id: str) -> AdvanceResult:
        return await self._adapter._execute_node(
            context,
            self._spec,
            self._by_id[part_id],
            self._dependencies.get(part_id, ()),
            self._root,
        )

    async def cancel_parts(self, context: ExecutionContext) -> bool:
        await self._adapter.cancel_provider_work(
            context.run_id, context.generation, context.worker_id
        )
        return True


class GraphExecutionAdapter:
    def __init__(
        self,
        *,
        store: RunStore,
        coordinator: DependencyCoordinator,
        context_of: ContextFactory,
        finalize: FinalizeRun,
        settle_failure: PartFailureSettler,
        batch: BatchAxisOperations,
        pool_for_node: NodePoolResolver,
        restored_run: RestoredRunSource,
        compilers: CompilerRegistry,
        graph_jobs: GraphJobExecutor | None = None,
    ) -> None:
        self._store = store
        self._coordinator = coordinator
        self._context_of = context_of
        self._finalize = finalize
        self._settle_failure = settle_failure
        self._batch = batch
        self._pool_for_node = pool_for_node
        self._restored_run = restored_run
        self._compilers = compilers
        self._graph_jobs = graph_jobs

    async def execute_restored(
        self,
        run_id: str,
        generation: int,
        spec: DeclarativeJobSpec,
        compiled: CompiledJob,
        worker_id: str,
    ) -> None:
        if (await self._store.status(run_id)).status is not RunStatus.WAITING:
            await self._store.transition_run(
                run_id,
                RunStatus.PLANNING,
                expected_generation=generation,
            )
            await self._store.transition_run(
                run_id,
                RunStatus.READY,
                expected_generation=generation,
            )
        await self._store.transition_run(
            run_id,
            RunStatus.RUNNING,
            expected_generation=generation,
        )
        root = spec.document_path.parent if spec.document_path else Path.cwd()
        by_id = {part.id: part for part in compiled.request.parts}
        context = await self._context_of(run_id, generation, worker_id)
        adapter = _GraphNodeAdapter(self, spec, by_id, compiled.dependencies, root)
        completed = await self._coordinator.run(
            run_id,
            scheduling=DependencyScheduling(
                dependencies=compiled.dependencies,
                minimums=compiled.dependency_minimums,
                continue_independent_work=spec.failure.continue_independent_work,
                max_parallel=None,
                generation=generation,
            ),
            adapter=adapter,
            context=context,
        )
        if completed:
            await self._finalize(run_id, generation)

    async def cancel_provider_work(self, run_id: str, generation: int, worker_id: str) -> bool:
        settled = True
        if self._graph_jobs is not None:
            settled = await self._graph_jobs.cancel(
                await self._context_of(run_id, generation, worker_id)
            )
        spec, _compiled = await self._restored_run(run_id)
        root = spec.document_path.parent if spec.document_path else Path.cwd()
        jobs = spec.raw.get("jobs")
        if not isinstance(jobs, Mapping):
            raise ConfigurationError("graph run has no jobs mapping")
        for part in await self._store.parts(run_id):
            stored = await self._store.batch_snapshot(
                run_id, part.part_id, expected_generation=generation
            )
            if stored is None:
                continue
            stored_snapshot = BatchJobSnapshot.from_json(stored)
            if stored_snapshot.status in _TERMINAL_BATCH_STATUSES:
                continue
            node = jobs.get(part.part_id)
            if not isinstance(node, Mapping):
                raise ConfigurationError(f"graph node {part.part_id!r} is missing")
            node_spec = _graph_node_spec(spec, part.part_id, node, root)
            if node_spec.pool_path is None and node_spec.compile_pool_config is None:
                raise ConfigurationError(f"graph node {part.part_id!r} has no pool")
            pool = await self._pool_for_node(run_id, part.part_id, node_spec)
            if not isinstance(pool, BatchPool):
                raise ConfigurationError(
                    f"Graph node {part.part_id!r} has a provider batch but no batch pool"
                )
            compiled = await _offload(self._compilers.compile, node_spec)
            part_settled = await self._batch.settle_provider_batch(
                run_id,
                part.part_id,
                generation=generation,
                worker_id=worker_id,
                pool=pool,
                compiled=compiled,
                stored_snapshot=stored_snapshot,
            )
            settled = settled and part_settled
        return settled

    async def _execute_node(
        self,
        context: ExecutionContext,
        spec: DeclarativeJobSpec,
        part: Part,
        needs: tuple[str, ...],
        root: Path,
    ) -> AdvanceResult:
        run_id = context.run_id
        generation = context.generation
        pool: OnlinePool | BatchPool | None = None
        try:
            node = json.loads(part.content)
            if not isinstance(node, dict):
                raise ConfigurationError(f"graph node {part.id!r} must be a mapping")
            node_spec = _graph_node_spec(spec, part.id, node, root)
            states = {item.part_id: item for item in await self._store.parts(run_id)}
            upstream = _materialize_graph_inputs(node, needs, states)
            if "graph_job" in self._compilers.descriptor(node_spec.kind).capabilities:
                if self._graph_jobs is None:
                    raise ConfigurationError("graph job executor is missing")
                parent_compiled = (await self._restored_run(run_id))[1]
                templates = parent_compiled.graph_node_jobs
                if part.id not in templates:
                    raise ConfigurationError("graph node lacks its captured compiled template")
                return await self._graph_jobs.execute(
                    context,
                    part.id,
                    node_spec,
                    templates[part.id],
                    upstream,
                    tuple(states[dependency] for dependency in needs),
                )
            template: CompiledJob | None = None
            if node.get("inputs") and callable(
                getattr(self._compilers.compiler(node_spec.kind), "compile_graph_node", None)
            ):
                parent_compiled = (await self._restored_run(run_id))[1]
                templates = getattr(parent_compiled, "graph_node_jobs", {})
                template = templates.get(part.id)
            if template is not None and template.graph_input_materializer is not None:
                materialized_job = await _offload(template.graph_input_materializer, upstream)
                node_spec = replace(
                    node_spec,
                    job=materialized_job,
                    raw={**node_spec.raw, "job": dict(materialized_job)},
                    document_path=None,
                )
                node_compiled = await _offload(self._compilers.compile, node_spec)
                request = node_compiled.request
            else:
                node_compiled = await _offload(self._compilers.compile, node_spec)
                request = node_compiled.request
                if upstream:
                    request = replace(
                        request,
                        messages=(
                            *request.messages,
                            Message.user(
                                "Materialized upstream outputs:\n"
                                + json.dumps(upstream, sort_keys=True)
                            ),
                        ),
                    )
            if node_spec.pool_path is None and node_spec.compile_pool_config is None:
                raise ConfigurationError(f"graph node {part.id!r} requires a pool")
            pool = await self._pool_for_node(run_id, part.id, node_spec)
            await self._store.transition_part(
                run_id,
                part.id,
                WorkStatus.RUNNING,
                expected_generation=generation,
            )
            is_batch = isinstance(pool, BatchPool)
            existing_batch = (
                await self._store.batch_snapshot(run_id, part.id, expected_generation=generation)
                if is_batch
                else None
            )
            preview = await _offload(pool.explain, request)
            node_plan = preview.plan
            if existing_batch is None:
                await self._store.record_graph_plan_cost(
                    run_id,
                    part.id,
                    node_plan,
                    forecast=preview.forecast,
                    expected_generation=generation,
                )
            if isinstance(pool, BatchPool):
                batch_result = await self._batch.advance_batch_part(
                    run_id, part.id, generation, pool, request, node_compiled, context.worker_id
                )
                if isinstance(batch_result, AdvanceDeferred):
                    await self._store.transition_part(
                        run_id,
                        part.id,
                        WorkStatus.PENDING,
                        expected_generation=generation,
                    )
                    return batch_result
                response = batch_result.response
            elif isinstance(pool, OnlinePool):
                response = await pool.execute_plan(
                    request,
                    node_plan,
                    validate_result=node_compiled.validator,
                    observer=self._store.durable_observer(
                        run_id,
                        generation=generation,
                        part_id=part.id,
                        unit_id=part.id,
                    ),
                    max_attempts=node_spec.failure.max_attempts_per_unit,
                )
            else:
                raise ConfigurationError("Graph node resolved to an unsupported pool type")
            output = response.content
            if output is None:
                output = json.dumps(
                    {key: item.content for key, item in response.items.items()}, sort_keys=True
                )
            node_item = response.items.get(part.id)
            model_names = node_item.model_names if node_item is not None else response.model_names
            await self._store.transition_part(
                run_id,
                part.id,
                WorkStatus.SUCCEEDED,
                output=output,
                cost=response.cost,
                expected_generation=generation,
                ballots=extract_ballots(node_compiled, part.id, output, model_names),
            )
            return AdvanceCompleted(response=response)
        except (GenerationMismatchError, WorkerLeaseError):
            raise
        except Exception as exc:
            if await self._batch.part_has_live_provider_batch(run_id, part.id, generation):
                raise
            settled = await self._settle_failure(run_id, part.id, generation, exc, pool)
            if settled:
                return AdvanceFailed(error=ExecutionError.capture(exc, stage=_failure_stage(exc)))
            retry_after = None if pool is None else _cooling_retry_after(pool)
            return AdvanceDeferred(
                wakeup_in_seconds=COOLING_RETRY_FLOOR_SECONDS
                if retry_after is None
                else max(retry_after, COOLING_RETRY_FLOOR_SECONDS)
            )


def _materialize_graph_inputs(
    node: Mapping[str, Any],
    needs: tuple[str, ...],
    states: Mapping[str, PartView],
) -> Mapping[str, Any]:
    bindings = node.get("inputs", {})
    if not bindings:
        return {dependency: states[dependency].output for dependency in needs}
    if not isinstance(bindings, Mapping):
        raise ConfigurationError("graph node inputs must be a mapping")
    materialized: dict[str, Any] = {}
    for name, raw_binding in bindings.items():
        if not isinstance(raw_binding, Mapping) or not isinstance(raw_binding.get("from"), str):
            raise ConfigurationError(f"graph input {name!r} requires a from reference")
        segments = str(raw_binding["from"]).split(".")
        source = segments.pop(0)
        output = states[source].output
        if output is None:
            raise RuntimeError(f"graph input {name!r} source {source!r} has no accepted output")
        try:
            value: Any = json.loads(output)
        except json.JSONDecodeError:
            value = output
        if segments and segments[0] == "result":
            segments.pop(0)
        for segment in segments:
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
            if isinstance(value, Mapping) and segment in value:
                value = cast(Mapping[str, Any], value)[segment]
            elif (
                isinstance(value, list)
                and (index := _graph_array_index(segment, len(value))) is not None
            ):
                value = value[index]
            else:
                raise ConfigurationError(
                    f"graph input {name!r} cannot resolve {raw_binding['from']!r}"
                )
        materialized[str(name)] = value
    return materialized


def _graph_array_index(segment: str, length: int) -> int | None:
    if not segment.isascii() or not segment.isdecimal():
        return None
    digits = segment.lstrip("0") or "0"
    if len(digits) > len(str(length)):
        return None
    index = int(digits)
    return index if index < length else None
